"""List specialist downloads or fetch the pinned files for one capability."""
import argparse
import hashlib
import json
from pathlib import Path

from omni_llm.config import MODELS


def main():
    catalog = json.loads((Path(__file__).parent / "catalog/models.json").read_text())
    groups = catalog["groups"]
    tools = catalog["tools"]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    fetch = sub.add_parser("fetch")
    fetch.add_argument("tool", choices=sorted(tools))
    check = sub.add_parser("check")
    check.add_argument("tool", choices=sorted(set(tools) - {"planner"}))
    args = parser.parse_args()
    if args.action == "check":
        from omni_llm.reference.media.probe import check as check_runtime
        check_runtime(args.tool)
        print("Runtime prerequisites found.")
        return
    if args.action == "list":
        for name, keys in tools.items():
            files = {f["sha256"]: f["bytes"] for k in keys for f in groups[k]["files"]}
            gated = " (publisher approval required)" if any(groups[k]["gated"] for k in keys) else ""
            print(f"{name:10s} {sum(files.values()) / 1e9:7.2f} GB{gated}")
        return
    from huggingface_hub import hf_hub_download

    for key in tools[args.tool]:
        group = groups[key]
        for entry in group["files"]:
            dest = hf_hub_download(group["repo"], entry["path"], revision=group["revision"],
                                   local_dir=MODELS / group["repo"])
            with open(dest, "rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != entry["sha256"]:
                raise ValueError(f"Checksum mismatch for {dest}")
    print(f"{args.tool} weights are ready in {MODELS}")


if __name__ == "__main__":
    main()
