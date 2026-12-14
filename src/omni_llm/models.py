"""Manage individual downloads for a model configuration."""

import argparse
import hashlib
from pathlib import Path

from .config import MODELS
from .profile import CATALOG, TEMPLATE, load_profile


def downloads(profile, tool):
    """Return pinned dependencies and the separately managed primary model, if any."""
    spec = profile.capabilities.get(tool)
    if spec and spec.adapter:
        return [], "adapter"
    groups = [
        CATALOG["groups"][k] for k in CATALOG["tools"][spec.backend if spec else tool]
    ]
    if tool == "planner":
        if profile.planner.get("provider") == "chat-completions":
            return [], "endpoint"
        groups = [
            group
            for group, key in zip(groups, ("gguf", "tokenizer"))
            if key not in profile.planner
        ]
        return groups, "local planner files" if len(groups) != 2 else ""
    if spec:
        groups = [group for group in groups if group["repo"] not in spec.dependencies]
    if spec and spec.directory is not None:
        return [g for g in groups if g["repo"] != spec.original], (
            f"snapshot {spec.model}@{spec.revision or 'main'} (size unknown)"
            if spec.remote
            else f"local {spec.checkpoint}"
        )
    return groups, ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="TOML model configuration (also OMNI_CONFIG).")
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    init.add_argument("path", nargs="?", default="models.toml", type=Path)
    sub.add_parser("list")
    for command in ("fetch", "check"):
        sub.add_parser(command).add_argument("tool")
    args = parser.parse_args()
    if args.action == "init":
        try:
            with args.path.open("x") as dest:
                dest.write(TEMPLATE.read_text())
        except FileExistsError:
            parser.error(f"File already exists: {args.path}")
        print(args.path)
        return
    profile = load_profile(args.config)
    tools = dict.fromkeys([*CATALOG["tools"], *profile.capabilities])
    if args.action == "list":
        for name in tools:
            groups, special = downloads(profile, name)
            files = {f["sha256"]: f["bytes"] for g in groups for f in g["files"]}
            gated = (
                " (publisher approval required)"
                if any(g["gated"] for g in groups)
                else ""
            )
            size = f"{sum(files.values()) / 1e9:.2f} GB" if groups else ""
            model = profile.capabilities.get(name)
            label = model.name if model else ""
            print(f"{name:10s} {size} {label} {special}{gated}".rstrip())
        return
    if args.tool not in tools:
        parser.error(f"Unknown configured capability {args.tool}")
    groups, special = downloads(profile, args.tool)
    spec = profile.capabilities.get(args.tool)
    if args.tool == "planner":
        for key in ("gguf", "tokenizer"):
            if key in profile.planner and not Path(profile.planner[key]).is_file():
                parser.error(f"Missing {key}: {profile.planner[key]}")
    if spec and spec.checkpoint and not spec.checkpoint.is_dir():
        parser.error(f"Missing local checkpoint directory: {spec.checkpoint}")
    if spec:
        for directory in spec.dependencies.values():
            if not Path(directory).is_dir():
                parser.error(f"Missing dependency directory: {directory}")
    if args.action == "check":
        if args.tool == "planner" or (spec and spec.adapter):
            parser.error("Runtime probing is available for reference media workers")
        from .reference.media.probe import check

        check(spec.backend if spec else args.tool)
        print("Runtime prerequisites found.")
        return
    if spec and spec.remote:
        from huggingface_hub import snapshot_download

        snapshot_download(
            spec.model, revision=spec.revision or "main", local_dir=spec.directory
        )
    if groups:
        from huggingface_hub import hf_hub_download
    for group in groups:
        for entry in group["files"]:
            dest = hf_hub_download(
                group["repo"],
                entry["path"],
                revision=group["revision"],
                local_dir=MODELS / group["repo"],
            )
            with open(dest, "rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != entry["sha256"]:
                raise ValueError(f"Checksum mismatch for {dest}")
    print(f"{args.tool}: {special or 'pinned checkpoint files verified'}")


if __name__ == "__main__":
    main()
