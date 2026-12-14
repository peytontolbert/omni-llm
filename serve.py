"""Start the Gemma planner and local chat UI together."""

import os
import subprocess
import sys
import time
from pathlib import Path
from socket import create_connection

from config import PLANNER_PORT

HERE = Path(__file__).resolve().parent


def busy(port):
    try:
        with create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def main():
    port = int(os.environ.get("OMNI_CHAT_PORT", "7878"))
    if busy(port) or busy(PLANNER_PORT):
        raise SystemExit(
            f"Chat or planner port is already in use. The default chat URL is http://127.0.0.1:{port}/"
        )
    children = []
    try:
        def start(script):
            child = subprocess.Popen(
                [sys.executable, "-u", str(HERE / script)],
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            children.append(child)
            return child

        planner = start("planner.py")
        print("Starting the local Gemma planner service...", flush=True)
        while not busy(PLANNER_PORT):
            if planner.poll() is not None:
                raise SystemExit("Gemma exited during startup. See its message above.")
            time.sleep(0.5)
        start("app.py")
        print(f"Open http://127.0.0.1:{port}/", flush=True)
        while all(p.poll() is None for p in children):
            time.sleep(1)
        if any(p.returncode for p in children):
            raise SystemExit("A local service exited. See its message above.")
    except KeyboardInterrupt:
        pass
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            p.wait()


if __name__ == "__main__":
    main()
