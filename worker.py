"""Run one studio turn in an isolated specialist process."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from config import SOURCES
from specialists import TOOLS

MEDIA = Path(__file__).resolve().parent / "media"


def metric_artifacts(out, source):
    import numpy as np
    import trimesh
    from PIL import Image

    with np.load(out / "geometry.npz") as geometry:
        valid = geometry["valid"]
        depth = geometry["depth_m"]
        if not valid.any():
            raise ValueError("The model found no valid depth estimates.")
        low, high = np.percentile(depth[valid], [2, 98])
        preview = np.zeros(depth.shape, dtype="uint8")
        preview[valid] = 255 * np.clip((depth[valid] - low) / max(high - low, 1e-9), 0, 1)
        Image.fromarray(preview).save(out / "depth.png")
        with Image.open(source) as image:
            colors = np.asarray(image.convert("RGB"))[valid]
        trimesh.points.PointCloud(geometry["xyz"][valid], colors=colors).export(out / "points.ply")
    return [("depth.png", "Estimated metric depth", "map"),
            ("points.ply", "Point cloud", "file"), ("geometry.npz", "Geometry arrays", "file")]


def execute(kind, prompt, paths, out, seed):
    from run import render

    if kind == "maps":
        render("metric", prompt, paths, out, seed)
        metric_artifacts(out, paths["image"])
        kind = "normal"
    assets = render(kind, prompt, paths, out, seed)
    if kind == "metric":
        return metric_artifacts(out, paths["image"])
    if kind == "mask":
        from PIL import Image
        with Image.open(out / "cutout.png") as cutout:
            cutout.getchannel("A").point(lambda a: 255 if a >= 128 else 0).save(out / "mask.png")
    known = {
        "z-image": [("image.png", "Generated image", "image")],
        "features": [("spatial-features.npy", "DINOv3 feature grid", "file")],
        "relative": [("depth.png", "Relative depth", "map"), ("relative-depth.npy", "Depth array", "file")],
        "normal": [("normals.png", "Surface normals", "map"), ("normals.npy", "Normal vectors", "file")],
    }
    if kind in ("flf", "s2v", "animate"):
        return [("clip.mp4", "Wan video", "video")]
    return known.get(kind, assets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["image", "video", "maps", "mesh", "mask", *TOOLS])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = json.loads(args.inputs.read_text()) if args.inputs else {}
    if args.source:
        paths["image"] = str(args.source.resolve())
    sys.path.insert(0, str(MEDIA))
    for key, name in [("TRELLIS_SOURCE", "TRELLIS.2"), ("HY3D_SOURCE", "Hunyuan3D-2")]:
        sys.path.insert(0, str(os.getenv(key, SOURCES / name)))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch

    torch.set_num_threads(4)
    with torch.inference_mode():
        if args.kind in ("image", "video", "mesh"):
            filename = {"image": "image.png", "video": "clip.mp4", "mesh": "object.glb"}[args.kind]
            mode = "far" if args.kind == "video" and args.source else args.kind
            with TemporaryDirectory(dir=args.out.parent) as scratch:
                execute(mode, args.prompt, paths, Path(scratch), args.seed)
                (Path(scratch) / filename).replace(args.out)
        else:
            args.out.mkdir()
            assets = execute(args.kind, args.prompt, paths, args.out, args.seed)
            if args.kind in TOOLS:
                (args.out / "outputs.json").write_text(json.dumps(assets))


if __name__ == "__main__":
    main()
