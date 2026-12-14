"""User-owned paths shared by the web app, planner and media workers."""
import os
from pathlib import Path


def location(name, default):
    return Path(os.getenv(name, default)).expanduser().resolve()


base = location("XDG_DATA_HOME", Path.home() / ".local/share") / "omni-llm"
DATA_DIR = location("OMNI_CHAT_DATA", base / "studio")
MODELS = location("OMNI_MODELS", base / "models")
SOURCES = location("OMNI_SOURCES", base / "sources")
PLANNER_PORT = int(os.getenv("OMNI_PLANNER_PORT", "7880"))
