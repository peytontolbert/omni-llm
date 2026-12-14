"""Launch the local studio, optionally with its reference planner."""

import argparse
import os
import subprocess
import sys
import time
from socket import create_connection

from omni_llm.config import PLANNER_PORT


def busy(port):
    try:
        with create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tools-only",
        action="store_true",
        help="Start without the bundled planner service.",
    )
    parser.add_argument(
        "--install-viewer",
        action="store_true",
        help="Install the pinned Three.js viewer with npm and exit.",
    )
    parser.add_argument("--config", help="TOML model configuration (also OMNI_CONFIG).")
    args = parser.parse_args()
    if args.config:
        os.environ["OMNI_CONFIG"] = args.config
    if args.install_viewer:
        from pathlib import Path
        from shutil import copyfile
        from omni_llm.config import DATA_DIR

        directory = DATA_DIR / "viewer"
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("package.json", "package-lock.json"):
            copyfile(Path(__file__).with_name("web") / name, directory / name)
        subprocess.run(
            ["npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"],
            cwd=directory,
            check=True,
        )
        return
    import uvicorn
    from .app import app, recover, runtime

    port = int(os.environ.get("OMNI_CHAT_PORT", "7878"))
    local_planner = runtime.planner is None and not args.tools_only
    if busy(port) or (local_planner and (port == PLANNER_PORT or busy(PLANNER_PORT))):
        raise SystemExit("Studio or reference planner port is already in use.")
    child = None
    try:
        if local_planner:
            planner_env = os.environ.copy()
            for key, variable in (("gguf", "OMNI_GGUF"), ("tokenizer", "OMNI_TOKENIZER")):
                if key in runtime.profile.planner:
                    planner_env[variable] = runtime.profile.planner[key]
            child = subprocess.Popen(
                [sys.executable, "-m", "omni_llm.reference.gemma.planner"], env=planner_env
            )
            while not busy(PLANNER_PORT):
                if child.poll() is not None:
                    raise SystemExit(
                        "Reference planner exited during startup. Install the gemma extra or select another planner."
                    )
                time.sleep(0.2)
        recover()
        uvicorn.run(app, host="127.0.0.1", port=port)
    finally:
        if child and child.poll() is None:
            child.terminate()
            child.wait()


if __name__ == "__main__":
    main()
