"""User-owned paths shared by the web app, planner and media workers."""

import json
import os
from pathlib import Path


def location(name, default):
    return Path(os.getenv(name, default)).expanduser().resolve()


base = location("XDG_DATA_HOME", Path.home() / ".local/share") / "omni-llm"
DATA_DIR = location("OMNI_CHAT_DATA", base / "studio")
MODELS = location("OMNI_MODELS", base / "models")
SOURCES = location("OMNI_SOURCES", base / "sources")
PLANNER_PORT = int(os.getenv("OMNI_PLANNER_PORT", "7880"))


def checkpoint_path(relative):
    """Resolve a reference worker file, optionally against its selected checkpoint."""
    path = Path(relative)
    repo = "/".join(path.parts[:2])
    directory = json.loads(os.getenv("OMNI_WORKER_CHECKPOINTS", "{}")).get(repo)
    if directory:
        return Path(directory).joinpath(*path.parts[2:])
    return MODELS / path
