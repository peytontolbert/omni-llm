"""Single-user web interface for an OmniLLM runtime."""

import base64
from concurrent.futures import ThreadPoolExecutor
import io
from importlib import import_module
import json
import os
from pathlib import Path
import secrets
import threading
import uuid
from pydantic import field_validator
from .input_media import store_media
from omni_llm.specialists import FIELDS, OPTIONAL

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from omni_llm.config import DATA_DIR
from omni_llm.runtime import OmniLLM

HERE = Path(__file__).resolve().parent / "web"
DATA = DATA_DIR / "conversations"
DATA.mkdir(parents=True, exist_ok=True)


def configured_runtime():
    factory = os.getenv("OMNI_FACTORY")
    if factory and os.getenv("OMNI_CONFIG"):
        raise ValueError("Select either OMNI_CONFIG or OMNI_FACTORY")
    if not factory:
        return OmniLLM.from_config()
    module, name = factory.split(":", 1)
    runtime = getattr(import_module(module), name)()
    if not isinstance(runtime, OmniLLM):
        raise TypeError("OMNI_FACTORY must return an OmniLLM instance")
    return runtime


runtime = configured_runtime()
app = FastAPI(docs_url=None, redoc_url=None)
# Serve the local Three.js package, including its glTF loader.
three = os.environ.get("OMNI_THREE_DIR", str(DATA_DIR / "viewer/node_modules/three"))
app.mount("/viewer/three", StaticFiles(directory=three, check_dir=False), name="three")
queue = ThreadPoolExecutor(max_workers=1)
lock = threading.RLock()


class Turn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    mode: str = "auto"
    fields: dict[str, str] = Field(default_factory=dict, max_length=8)

    @field_validator("mode")
    @classmethod
    def valid_mode(cls, value):
        if value not in ("auto", *runtime.modes):
            raise ValueError("Unknown output mode")
        return value

    @field_validator("fields")
    @classmethod
    def valid_fields(cls, fields):
        if set(fields) - FIELDS.keys() or sum(map(len, fields.values())) > 70_000_000:
            raise ValueError("Unknown input role or combined attachments too large")
        return fields

    image: str | None = Field(default=None, max_length=12000000)
    use_previous: bool = True


def directory(sid):
    if len(sid) != 32 or any(c not in "0123456789abcdef" for c in sid):
        raise HTTPException(404)
    folder = DATA / sid
    if not (folder / "session.json").is_file():
        raise HTTPException(404)
    return folder


def read(d):
    return json.loads((d / "session.json").read_text())


def save(d, v):
    tmp = d / "session.tmp"
    tmp.write_text(json.dumps(v))
    tmp.replace(d / "session.json")


def update(d, fn):
    with lock:
        state = read(d)
        fn(state)
        save(d, state)


def run_turn(d, jid):
    with lock:
        state = read(d)
    item = next(t for t in state["turns"] if t["id"] == jid)
    work = d / jid

    def change(**kw):
        update(d, lambda st: next(t for t in st["turns"] if t["id"] == jid).update(kw))

    def stage(msg):
        change(status="running", progress=msg)

    try:
        stage("Preparing your request")
        source = d / item["source"] if item.get("source") else None
        fields = item.get("fields", {})
        history = []
        for previous in state["turns"][:-1][-10:]:
            history.append({"role": "user", "content": previous["text"]})
            if previous["status"] == "done":
                history.append({"role": "assistant", "content": previous["reply"] + " " + previous.get("prompt", "")})
        plan = runtime.plan(item["text"], item["requested"], history=history, has_image=bool(source), roles=list(fields))
        chosen, prompt, answer, wants_ref = plan.mode, plan.prompt, plan.reply, plan.use_image
        change(mode=chosen, prompt=prompt)
        if chosen == "chat":
            change(
                status="done",
                progress="",
                reply=answer or "What would you like to make?",
            )
            return
        if item.get("upload") and chosen == "image":
            change(
                status="done",
                progress="",
                reply="The image tool currently generates from text. I can use your image for a mask, depth and normals, or a 3D mesh.",
            )
            return
        assets = []

        def collect(generated):
            for asset in generated:
                assets.append(dict(path=str(asset.path.relative_to(d)), label=asset.label, kind=asset.kind))

        paths = {k: (v if k == "transcript" else str(d / v)) for k, v in fields.items()}
        use_source = item.get("upload") or wants_ref or chosen in runtime.tools or item["requested"] in ("mask", "maps")
        if source and use_source:
            paths["image"] = str(source)
        if chosen == "mesh":
            if "image" not in paths:
                stage("Generating a reference image")
                reference = runtime.generate("image", prompt + ". A single subject centered on a plain background.",
                                             output_dir=work / "reference", seed=item["seed"])
                collect(reference)
                paths["image"] = str(next(a.path for a in reference if a.kind == "image"))
            stage("Extracting the foreground")
            mask = runtime.generate("mask", prompt, output_dir=work / "foreground", inputs=paths, seed=item["seed"])
            cutout = next((a for a in mask if a.kind == "image"), None)
            if cutout is None:
                raise ValueError("Mesh preparation needs a cutout image from the foreground specialist")
            collect([cutout])
            paths["image"] = str(cutout.path)
        required = runtime.tools[chosen][1] if chosen in runtime.tools else ["image"] if chosen in ("mask", "maps") else []
        missing = [FIELDS.get(k, "Reference image") for k in required if k not in paths]
        if missing:
            change(status="done", progress="", reply="Attach: " + ", ".join(missing) + ".")
            return
        name = runtime.name("far" if chosen == "video" and "image" in paths else chosen)
        stage("Running " + name)
        collect(runtime.generate(chosen, prompt, output_dir=work / "result", inputs=paths, seed=item["seed"]))
        change(status="done", progress="", assets=assets, reply=name + " completed.")
    except Exception as exc:
        change(status="error", progress="", reply=str(exc)[:650])


@app.middleware("http")
async def local_only(request, call_next):
    from urllib.parse import urlsplit
    from starlette.responses import PlainTextResponse

    host = request.headers.get("host", "").split(":")[0]
    origin = request.headers.get("origin")
    if host not in ("localhost", "127.0.0.1") or (
        origin and urlsplit(origin).netloc != request.headers.get("host")
    ):
        return PlainTextResponse("Local requests only", status_code=403)
    return await call_next(request)


@app.get("/api/tools")
def catalog():
    return {
        k: dict(name=runtime.name(k), required=v[1], optional=OPTIONAL.get(k, []))
        for k, v in runtime.tools.items()
    }


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/viewer.html")
def viewer():
    return FileResponse(HERE / "viewer.html")


@app.post("/api/session")
def new_session():
    sid = uuid.uuid4().hex
    d = DATA / sid
    d.mkdir(mode=0o700)
    save(d, dict(id=sid, model=runtime.planner_name, turns=[]))
    return read(d)


@app.get("/api/session/{sid}")
def session(sid: str):
    with lock:
        return read(directory(sid))


@app.post("/api/session/{sid}/turn", status_code=202)
def submit(sid: str, body: Turn):
    d = directory(sid)
    with lock:
        st = read(d)
        if any(t["status"] in ("queued", "running") for t in st["turns"]):
            raise HTTPException(409, "A response is running in this conversation.")
        jid = uuid.uuid4().hex
        work = d / jid
        source = None
        if body.image:
            try:
                raw = base64.b64decode(body.image.split(",", 1)[-1], validate=True)
                with Image.open(io.BytesIO(raw)) as im:
                    if im.width * im.height > 20000000:
                        raise ValueError("too many pixels")
                    im = ImageOps.exif_transpose(im).convert("RGBA")
                    im.thumbnail((2048, 2048))
                    work.mkdir()
                    im.save(work / "upload.png")
                    source = str((work / "upload.png").relative_to(d))
            except Exception:
                raise HTTPException(
                    400, "Use a PNG, JPEG or WebP image under 8 MB and 20 megapixels."
                )
        else:
            work.mkdir()
            if body.use_previous:
                for old in reversed(st["turns"]):
                    refs = [a["path"] for a in old["assets"] if a["kind"] == "image"]
                    if refs or old.get("upload"):
                        source = refs[0] if refs else old["source"]
                        break
        try:
            fields = store_media(work, body.fields)
        except Exception as exc:
            import shutil

            shutil.rmtree(work, ignore_errors=True)
            raise HTTPException(
                400, "Invalid media attachment. " + str(exc)[:160]
            ) from exc
        if body.use_previous and "audio" not in fields:
            for old in reversed(st["turns"]):
                if body.mode not in ("auto", "speech", "s2v", "separate"):
                    break
                clips = [a["path"] for a in old["assets"] if a["kind"] == "audio"]
                if clips:
                    fields["audio"] = clips[0]
                    break
        t = dict(
            fields=fields,
            id=jid,
            text=body.text.strip(),
            requested=body.mode,
            status="queued",
            progress="Waiting to run",
            assets=[],
            source=source,
            upload=bool(body.image),
            seed=secrets.randbelow(2**31),
            reply="",
        )
        st["turns"].append(t)
        save(d, st)
        queue.submit(run_turn, d, jid)
        return st


@app.get("/api/session/{sid}/file/{asset:path}")
def serve_asset(sid: str, asset: str):
    d = directory(sid)
    with lock:
        st = read(d)
    allowed = {a["path"] for t in st["turns"] for a in t["assets"]} | {
        t["source"] for t in st["turns"] if t.get("upload")
    }
    if (
        asset.endswith("/viewer.html")
        and str(Path(asset).with_name("object.glb")) in allowed
    ):
        return FileResponse(HERE / "viewer.html", headers={"Cache-Control": "no-cache"})
    if asset not in allowed:
        raise HTTPException(404)
    return FileResponse(d / asset)


def recover():
    for path in DATA.glob("*/session.json"):
        with lock:
            st = read(path.parent)
            for t in st["turns"]:
                if t["status"] in ("queued", "running"):
                    t.update(
                        status="error",
                        progress="",
                        reply="The local server restarted during this request. Send it again to retry.",
                    )
            save(path.parent, st)


if __name__ == "__main__":
    import uvicorn

    recover()
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("OMNI_CHAT_PORT", "7878")))
