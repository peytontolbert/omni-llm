"""Read an explicitly selected, user-owned TOML model configuration."""

from dataclasses import dataclass, field
from functools import partial
from importlib import import_module
import hashlib
import json
import os
from pathlib import Path
import re
import tomllib

from .config import MODELS
from .specialists import FIELDS, TOOLS

CATALOG = json.loads((Path(__file__).parent / "catalog/models.json").read_text())
TEMPLATE = Path(__file__).parent / "catalog/models.toml"


def table(value, label, allowed=None):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a TOML table")
    if allowed is not None and (unknown := value.keys() - set(allowed)):
        raise ValueError(f"Unknown {label} settings: {', '.join(sorted(unknown))}")
    return value


def string(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def symbol(name):
    module, sep, attr = name.partition(":")
    if not sep or not module or not attr.isidentifier():
        raise ValueError(f"Expected module:callable, got {name!r}")
    fn = getattr(import_module(module), attr)
    if not callable(fn):
        raise ValueError(f"{name} must be callable")
    return fn


@dataclass(frozen=True)
class Selection:
    backend: str
    name: str
    model: str
    original: str
    checkpoint: Path | None
    revision: str | None
    adapter: str | None
    options: dict
    required: tuple
    description: str
    dependencies: dict[str, str]

    @property
    def remote(self):
        return (
            not self.adapter
            and not self.checkpoint
            and (self.model != self.original or self.revision is not None)
        )

    @property
    def directory(self):
        if self.checkpoint:
            return self.checkpoint
        if self.remote:
            key = hashlib.sha256(
                (self.model + "\n" + (self.revision or "main")).encode()
            ).hexdigest()
            return MODELS / "configured" / key
        return None


@dataclass
class Profile:
    planner: dict = field(default_factory=dict)
    capabilities: dict[str, Selection] = field(default_factory=dict)

    def runtime(self):
        from .runtime import ChatCompletionsPlanner, OmniLLM, Specialist

        planner = None
        if self.planner.get("provider") == "chat-completions":
            key = self.planner.get("api_key_env")
            if key and not os.environ.get(key):
                raise ValueError(f"Set planner API key environment variable {key}")
            planner = ChatCompletionsPlanner(
                self.planner["base_url"],
                self.planner["model"],
                os.getenv(key) if key else None,
            )
        specialists = {}
        for key, spec in self.capabilities.items():
            if spec.adapter:
                render = partial(symbol(spec.adapter), **spec.options)
                specialists[key] = Specialist(spec.name, render)
        return OmniLLM(
            planner,
            planner_name=self.planner.get("name"),
            specialists=specialists,
            profile=self,
        )


def load_profile(path=None):
    path = path or os.environ.get("OMNI_CONFIG")
    if not path:
        return Profile()
    path = Path(path).expanduser().resolve()
    with path.open("rb") as stream:
        cfg = table(tomllib.load(stream), "config", ("planner", "capabilities"))
    planner = table(cfg.get("planner", {}), "planner")
    provider = planner.get("provider", "gemma")
    if provider == "gemma":
        table(planner, "planner", ("provider", "name", "gguf", "tokenizer"))
        for key in ("gguf", "tokenizer"):
            if key in planner:
                planner[key] = str(
                    (
                        path.parent / Path(string(planner[key], key)).expanduser()
                    ).resolve()
                )
    elif provider == "chat-completions":
        table(
            planner, "planner", ("provider", "base_url", "model", "name", "api_key_env")
        )
        for key in ("model", "base_url"):
            string(planner.get(key), f"planner.{key}")
    else:
        raise ValueError(f"Unknown planner provider {provider!r}")
    for key in ("name", "api_key_env"):
        if key in planner:
            string(planner[key], f"planner.{key}")
    selections = {}
    for key, raw in table(cfg.get("capabilities", {}), "capabilities").items():
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", key) or key in {
            "auto",
            "chat",
            "planner",
        }:
            raise ValueError(f"Invalid capability ID: {key}")
        spec = table(
            raw,
            key,
            (
                "dependencies",
                "backend",
                "model",
                "checkpoint",
                "revision",
                "name",
                "adapter",
                "options",
                "required",
                "description",
            ),
        )
        adapter = spec.get("adapter")
        if adapter is not None:
            string(adapter, f"{key}.adapter")
            table(spec, key, ("adapter", "options", "name", "required", "description"))
        elif "options" in spec:
            raise ValueError(f"{key}.options requires an adapter")
        backend = string(spec.get("backend", key), f"{key}.backend")
        if not adapter and (backend not in CATALOG["tools"] or backend == "planner"):
            raise ValueError(
                f"Unknown reference backend {backend!r} for {key}; use an adapter for other architectures"
            )
        original = (
            "" if adapter else CATALOG["groups"][CATALOG["tools"][backend][0]]["repo"]
        )
        model = (
            string(spec.get("model", original), f"{key}.model") if not adapter else ""
        )
        checkpoint = None
        if "checkpoint" in spec:
            if "revision" in spec or "model" in spec:
                raise ValueError(f"{key}: choose checkpoint or model/revision")
            checkpoint = (
                path.parent
                / Path(string(spec["checkpoint"], "checkpoint")).expanduser()
            ).resolve()
        revision = string(spec["revision"], "revision") if "revision" in spec else None
        default_roles = (
            TOOLS[backend][1]
            if backend in TOOLS
            else (["image"] if backend in ("far", "mask", "maps", "mesh") else [])
        )
        required = spec.get("required", default_roles)
        if not isinstance(required, list) or any(
            not isinstance(x, str) or x not in {"image", *FIELDS} for x in required
        ):
            raise ValueError(f"{key}.required must list supported input roles")
        name = string(
            spec.get("name", checkpoint.name if checkpoint else model or key),
            f"{key}.name",
        )
        desc = string(
            spec.get("description", TOOLS[backend][2] if backend in TOOLS else name),
            f"{key}.description",
        )
        dependencies = table(spec.get("dependencies", {}), f"{key}.dependencies")
        if dependencies:
            allowed = {
                CATALOG["groups"][g]["repo"] for g in CATALOG["tools"][backend]
            } - {original}
            table(dependencies, f"{key}.dependencies", allowed)
        dependencies = {
            repo: str((path.parent / Path(string(value, repo)).expanduser()).resolve())
            for repo, value in dependencies.items()
        }
        selections[key] = Selection(
            backend,
            name,
            model,
            original,
            checkpoint,
            revision,
            adapter,
            table(spec.get("options", {}), f"{key}.options"),
            tuple(required),
            desc,
            dependencies,
        )
    return Profile(planner, selections)
