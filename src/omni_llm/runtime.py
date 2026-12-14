"""Plan requests with a language model and run media specialists on demand."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import requests

from .config import PLANNER_PORT
from .specialists import TOOLS

MODES = ("chat", "image", "video", "mesh", "mask", "maps", *TOOLS)
GENERAL = {
    "image": "Image generation",
    "video": "Text to video",
    "far": "Image to video",
    "mesh": "Textured mesh",
    "mask": "Foreground mask",
    "maps": "Depth and surface normals",
}


@dataclass(frozen=True)
class Artifact:
    path: Path
    label: str
    kind: str


@dataclass(frozen=True)
class Plan:
    mode: str
    prompt: str
    reply: str
    use_image: bool


@dataclass(frozen=True)
class Specialist:
    name: str
    render: Callable[[str, Mapping[str, str], Path, int], Sequence[Artifact]]


class ChatCompletionsPlanner:
    """An adapter for a chat/completions endpoint that can return a JSON plan."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key

    def __call__(self, messages: list[dict[str, str]]) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = requests.post(
            self.url,
            headers=headers,
            json={
                "model": self.model,
                "messages": messages,
                "response_format": {"type": "json_object"},
            },
            timeout=(5, 360),
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        try:
            return json.loads(content)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "Chat endpoint returned an invalid JSON plan. Use a model that supports JSON mode."
            ) from exc


class OmniLLM:
    def __init__(
        self,
        planner: Callable | None = None,
        *,
        planner_name: str | None = None,
        specialists: Mapping[str, Specialist] | None = None,
    ):
        self.planner = planner
        self.planner_name = planner_name or (
            getattr(planner, "model", "Custom planner")
            if planner
            else "Gemma 4 12B IT · local GGUF"
        )
        self.specialists = dict(specialists or {})
        if unknown := self.specialists.keys() - (GENERAL.keys() | TOOLS.keys()):
            raise ValueError(f"Unknown capabilities: {', '.join(sorted(unknown))}")

    def name(self, capability: str) -> str:
        if capability in self.specialists:
            return self.specialists[capability].name
        return TOOLS[capability][0] if capability in TOOLS else GENERAL[capability]

    def plan(
        self,
        text: str,
        mode: str = "auto",
        *,
        history: Sequence[Mapping] = (),
        has_image: bool = False,
        roles: Sequence[str] = (),
    ) -> Plan:
        if mode not in ("auto", *MODES):
            raise ValueError(f"Unknown mode: {mode}")
        if mode not in ("auto", "chat"):
            return Plan(mode, text, "", has_image)
        descriptions = " ".join(
            f"{key} ({self.name(key)}): {desc}" for key, (_, _, desc) in TOOLS.items()
        )
        system = (
            "You are Omni-LLM, a creative assistant. Return exactly one JSON object with the keys "
            f"mode (one of {', '.join(MODES)}), prompt (complete specialist instructions), "
            "reply (answer conversational questions directly) and use_image (boolean). "
            f"Use image ({self.name('image')}) for ordinary text-to-image requests. Use video for ordinary "
            "video requests and mesh for a 3D object. Choose a specialized alternative such as z-image "
            "only when the user requests it. Use chat for questions. Preserve details from earlier turns. "
            "Use mask for the foreground "
            "and segment for named instances. Use an existing image for video only if requested. "
            "Do not claim a result before a tool runs. "
            f"Selected mode: {mode}. Reference image available: {has_image}. "
            f"Other input roles: {', '.join(roles)}. Additional tools: {descriptions}"
        )
        messages = [
            {"role": "system", "content": system},
            *history,
            {"role": "user", "content": text},
        ]
        if self.planner is None:
            content = json.dumps(messages, ensure_ascii=False)
            response = requests.post(
                f"http://127.0.0.1:{PLANNER_PORT}/plan",
                json={"content": content[-31500:]},
                timeout=(5, 360),
            )
            response.raise_for_status()
            obj = response.json()
        else:
            obj = self.planner(messages)
        if not isinstance(obj, Mapping) or obj.get("mode") not in MODES:
            raise ValueError("Planner returned an invalid mode")
        use_image = obj.get("use_image", False)
        if not isinstance(use_image, bool):
            raise ValueError("Planner use_image must be a boolean")
        return Plan(
            obj["mode"] if mode == "auto" else mode,
            str(obj.get("prompt") or text)[:4000],
            str(obj.get("reply") or ""),
            has_image and use_image,
        )

    def generate(
        self,
        capability: str,
        prompt: str,
        *,
        output_dir: str | Path,
        inputs: Mapping[str, str | Path] | None = None,
        seed: int = 42,
    ) -> list[Artifact]:
        """Write one generation into a new directory and return its artifacts."""
        paths = {
            key: str(value) if key == "transcript" else str(Path(value).resolve())
            for key, value in (inputs or {}).items()
        }
        if capability == "video" and "image" in paths:
            capability = "far"
        if capability not in GENERAL and capability not in TOOLS:
            raise ValueError(f"Unknown capability: {capability}")
        required = (
            TOOLS[capability][1]
            if capability in TOOLS
            else ["image"]
            if capability in ("far", "mesh", "mask", "maps")
            else []
        )
        if missing := set(required) - paths.keys():
            raise ValueError("Missing inputs: " + ", ".join(sorted(missing)))
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=False)
        if capability in self.specialists:
            assets = self.specialists[capability].render(prompt, paths, out, seed)
        elif capability == "maps":
            assets = [
                *self.generate(
                    "metric", prompt, output_dir=out / "metric", inputs=paths, seed=seed
                ),
                *self.generate(
                    "normal", prompt, output_dir=out / "normal", inputs=paths, seed=seed
                ),
            ]
        else:
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            if "OMNI_CHAT_GPU" in env:
                env["CUDA_VISIBLE_DEVICES"] = env["OMNI_CHAT_GPU"]
            request = {
                "mode": capability,
                "prompt": prompt,
                "paths": paths,
                "out": str(out),
                "seed": seed,
            }
            log = out / "backend.log"
            with log.open("w") as stream:
                proc = subprocess.run(
                    [sys.executable, "-m", "omni_llm.reference.worker"],
                    input=json.dumps(request),
                    text=True,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode:
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 1500))
                    detail = stream.read().decode(errors="replace").strip().splitlines()
                raise RuntimeError(
                    f"{capability} failed: {detail[-1] if detail else 'see backend.log'}"
                )
            assets = [
                Artifact(out / path, label, kind)
                for path, label, kind in json.loads((out / "outputs.json").read_text())
            ]
        result = []
        for asset in assets:
            path = (out / asset.path).resolve()
            if (
                not path.is_relative_to(out)
                or not path.is_file()
                or not path.stat().st_size
            ):
                raise ValueError(f"Invalid {capability} artifact: {asset.label}")
            result.append(Artifact(path, asset.label, asset.kind))
        if not result:
            raise ValueError(f"{capability} returned no artifacts")
        return result
