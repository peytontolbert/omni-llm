"""Local, single-user multimodal chat. Start with python app.py."""

import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import uuid
from pydantic import field_validator
from input_media import store_media
from specialists import TOOLS, FIELDS, OPTIONAL

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
from config import DATA_DIR, PLANNER_PORT

DATA = DATA_DIR / "conversations"
DATA.mkdir(parents=True, exist_ok=True)
MODEL = "Gemma 4 12B IT · local GGUF"
app = FastAPI(docs_url=None, redoc_url=None)
# Serve the local Three.js package, including its glTF loader.
three = os.environ.get("OMNI_THREE_DIR", str(HERE / "node_modules/three"))
app.mount("/viewer/three", StaticFiles(directory=three, check_dir=False), name="three")
queue = ThreadPoolExecutor(max_workers=1)
lock = threading.RLock()
MODES = ["chat", "image", "video", "mesh", "mask", "maps", *TOOLS]
SYSTEM = """You are Omni Gemma, a local creative assistant. Return a JSON object matching the schema. Decide whether the user wants a normal conversational answer, a new image, a text-to-video clip, a 3D mesh, a foreground mask, or depth/normals/point-cloud maps. Use mode chat for questions and answer them directly in reply. For generation, prompt is a complete visual description preserving the user's instructions, including the subject from earlier turns when relevant. For mesh, mask or maps, use_image is true if the user intends the supplied or previous image as the subject. Use it by default for masking a present image. A new unrelated subject should start fresh. For video, use_image is true only if the user requires an actual image as input. This version supports text-to-video and image-to-video. Do not describe a generated result before it exists."""


class Turn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    mode: str = "auto"
    fields: dict[str, str] = Field(default_factory=dict, max_length=8)

    @field_validator("mode")
    @classmethod
    def valid_mode(cls, value):
        if value not in ["auto", *MODES]:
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


def plan(text, mode, history, has_image, roles=()):
    if mode != "auto" and mode != "chat":
        # Explicit mode accepts the tool prompt verbatim, including labels and speech.
        return mode, text, "", has_image
    prompt = (
        SYSTEM
        + " The selected tool is "
        + mode
        + ". Reference image available: "
        + str(has_image)
        + "."
    )
    prompt += (
        " Available attachments: "
        + ", ".join(roles)
        + ". Additional tools: "
        + " ".join(f"{key} ({name}): {desc}" for key, (name, _, desc) in TOOLS.items())
    )
    prompt += " Use segment for individual or named masks. Use mask for the whole foreground. Only choose a specialist on a request to run it."
    messages = [{"role": "system", "content": prompt}]
    for item in history[-10:]:
        messages.append({"role": "user", "content": item["text"]})
        if item.get("status") == "done":
            messages.append(
                {
                    "role": "assistant",
                    "content": item["reply"] + " " + item.get("prompt", ""),
                }
            )
    messages.append({"role": "user", "content": text})
    instruction = (
        "Use these JSON keys: mode ("
        + ", ".join(MODES)
        + "), prompt (a complete specialist description), reply (a conversational answer if chatting), use_image (boolean)."
    )
    content = instruction + "\n" + json.dumps(messages, ensure_ascii=False)
    resp = requests.post(
        f"http://127.0.0.1:{PLANNER_PORT}/plan",
        json={"content": content[-31500:]},
        timeout=(5, 360),
    )
    if not resp.ok:
        raise RuntimeError("Gemma planning failed: " + resp.text[:300])
    obj = resp.json()
    chosen = obj["mode"] if mode == "auto" else mode
    if chosen not in MODES:
        raise ValueError("Gemma returned an unknown tool.")
    return (
        chosen,
        str(obj.get("prompt") or text)[:4000],
        str(obj.get("reply") or ""),
        bool(obj.get("use_image")),
    )


def worker(kind, prompt, source, out, seed, log, inputs=None):
    cmd = [
        sys.executable,
        str(HERE / "worker.py"),
        kind,
        "--out",
        str(out),
        "--prompt",
        prompt,
        "--seed",
        str(seed),
    ]
    if inputs:
        cmd += ["--inputs", str(inputs)]
    if source:
        cmd += ["--source", str(source)]
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if "OMNI_CHAT_GPU" in env:
        env["CUDA_VISIBLE_DEVICES"] = env["OMNI_CHAT_GPU"]
    cache = DATA.parent / "runtime-cache"
    cache.mkdir(exist_ok=True)
    env.update(
        HF_MODULES_CACHE=str(cache / "modules"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        VIBECODE_DIGEST_CACHE=str(cache / "digests"),
        XDG_CACHE_HOME=str(cache),
    )
    with log.open("ab") as f:
        p = subprocess.run(cmd, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode:
        lines = log.read_text(errors="replace").strip().splitlines()
        raise RuntimeError(
            kind
            + " failed. "
            + next(
                (line[:350] for line in reversed(lines) if line.strip()),
                str(p.returncode),
            )
        )


def run_turn(d, jid):
    with lock:
        state = read(d)
    item = next(t for t in state["turns"] if t["id"] == jid)
    work = d / jid
    log = work / "backend.log"

    def change(**kw):
        update(d, lambda st: next(t for t in st["turns"] if t["id"] == jid).update(kw))

    def stage(msg):
        change(status="running", progress=msg)

    try:
        stage("Gemma is reading your message")
        source = d / item["source"] if item.get("source") else None
        fields = item.get("fields", {})
        chosen, prompt, answer, wants_ref = plan(
            item["text"],
            item["requested"],
            state["turns"][:-1],
            bool(source),
            fields.keys(),
        )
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

        def add(path, label, kind):
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError("Missing output: " + label)
            assets.append(dict(path=str(path.relative_to(d)), label=label, kind=kind))

        seed = item["seed"]
        if chosen in TOOLS:
            title, required, _ = TOOLS[chosen]
            paths = {
                k: (v if k == "transcript" else str(d / v)) for k, v in fields.items()
            }
            if source:
                paths["image"] = str(source)
            missing = [
                FIELDS.get(k, "Reference image") for k in required if k not in paths
            ]
            if missing:
                change(
                    status="done",
                    progress="",
                    reply="Select "
                    + title
                    + " and attach: "
                    + ", ".join(missing)
                    + ".",
                )
                return
            stage("Running " + title)
            config = work / "inputs.json"
            config.write_text(json.dumps(paths))
            output = work / "result"
            if chosen == "speech" and item["requested"] == "speech":
                prompt = item["text"]
            worker(chosen, prompt, None, output, seed, log, inputs=config)
            for name, label, kind in json.loads((output / "outputs.json").read_text()):
                add(output / name, label, kind)
            change(
                status="done", progress="", assets=assets, reply=title + " completed."
            )
            return
        if chosen in ("image", "video"):
            name = "image.png" if chosen == "image" else "clip.mp4"
            stage(
                "Rendering with "
                + ("FLUX.2 klein" if chosen == "image" else "Wan2.1 AnyFlow")
            )
            worker(
                chosen,
                prompt,
                source
                if chosen == "video" and (item.get("upload") or wants_ref)
                else None,
                work / name,
                seed,
                log,
            )
            add(work / name, "Image" if chosen == "image" else "Video", chosen)
        else:
            if source and not (
                item.get("upload") or wants_ref or item["requested"] in ["mask", "maps"]
            ):
                source = None
            if source is None:
                if chosen in ("mask", "maps"):
                    change(
                        status="done",
                        progress="",
                        reply="Upload an image or generate one in this chat, then ask me for its mask or geometry maps.",
                    )
                    return
                stage("Creating a reference image with FLUX")
                source = work / "reference.png"
                worker(
                    "image",
                    prompt + ". A single subject centered on a plain background.",
                    None,
                    source,
                    seed,
                    log,
                )
                add(source, "Reference image", "image")
            if chosen == "maps":
                stage("Estimating depth and surface normals")
                target = work / "maps"
                worker("maps", prompt, source, target, seed, log)
                for name, label, kind in [
                    ("depth.png", "Depth preview", "map"),
                    ("normals.png", "Surface normals", "map"),
                    ("points.ply", "Point cloud", "file"),
                    ("geometry.npz", "Geometry arrays", "file"),
                ]:
                    add(target / name, label, kind)
            else:
                stage("Extracting the foreground")
                target = work / "foreground"
                worker("mask", prompt, source, target, seed, log)
                if chosen == "mask":
                    for name, label, kind in [
                        ("mask.png", "Foreground mask", "mask"),
                        ("alpha.png", "Soft alpha", "file"),
                        ("cutout.png", "Transparent cutout", "image"),
                    ]:
                        add(target / name, label, kind)
                else:
                    stage("Building a textured mesh with TRELLIS.2")
                    worker(
                        "mesh",
                        prompt,
                        target / "cutout.png",
                        work / "object.glb",
                        seed,
                        log,
                    )
                    add(work / "object.glb", "3D model · GLB", "mesh")
                    add(target / "cutout.png", "Source cutout", "image")
        change(
            status="done",
            progress="",
            reply={
                "image": "Generated with FLUX.2 klein.",
                "video": "Generated with Wan2.1 AnyFlow.",
                "mask": "Foreground mask and transparent cutout.",
                "maps": "Depth, surface normals and point cloud.",
                "mesh": "Textured mesh from the reference image.",
            }[chosen],
            assets=assets,
        )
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
        k: dict(name=v[0], required=v[1], optional=OPTIONAL.get(k, []))
        for k, v in TOOLS.items()
    }


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.post("/api/session")
def new_session():
    sid = uuid.uuid4().hex
    d = DATA / sid
    d.mkdir(mode=0o700)
    save(d, dict(id=sid, model=MODEL, turns=[]))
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
            progress="Waiting for the local GPU",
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
