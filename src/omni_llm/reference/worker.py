"""Run one studio turn in an isolated specialist process."""

import json
import os
from pathlib import Path
import sys

from omni_llm.config import SOURCES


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
        preview[valid] = 255 * np.clip(
            (depth[valid] - low) / max(high - low, 1e-9), 0, 1
        )
        Image.fromarray(preview).save(out / "depth.png")
        with Image.open(source) as image:
            colors = np.asarray(image.convert("RGB"))[valid]
        trimesh.points.PointCloud(geometry["xyz"][valid], colors=colors).export(
            out / "points.ply"
        )
    return [
        ("depth.png", "Estimated metric depth", "map"),
        ("points.ply", "Point cloud", "file"),
        ("geometry.npz", "Geometry arrays", "file"),
    ]


def execute(kind, prompt, paths, out, seed):
    from omni_llm.reference.media.run import render

    assets = render(kind, prompt, paths, out, seed)
    if kind == "metric":
        return metric_artifacts(out, paths["image"])
    if kind == "mask":
        from PIL import Image

        with Image.open(out / "cutout.png") as cutout:
            cutout.getchannel("A").point(lambda a: 255 if a >= 128 else 0).save(
                out / "mask.png"
            )
    known = {
        "image": [("image.png", "Image", "image")],
        "video": [("clip.mp4", "Video", "video")],
        "far": [("clip.mp4", "Video", "video")],
        "mesh": [("object.glb", "Textured mesh", "mesh")],
        "mask": [
            ("mask.png", "Foreground mask", "mask"),
            ("alpha.png", "Soft alpha", "file"),
            ("cutout.png", "Transparent cutout", "image"),
        ],
        "z-image": [("image.png", "Generated image", "image")],
        "features": [("spatial-features.npy", "DINOv3 feature grid", "file")],
        "relative": [
            ("depth.png", "Relative depth", "map"),
            ("relative-depth.npy", "Depth array", "file"),
        ],
        "normal": [
            ("normals.png", "Surface normals", "map"),
            ("normals.npy", "Normal vectors", "file"),
        ],
    }
    if kind in ("flf", "s2v", "animate"):
        return [("clip.mp4", "Wan video", "video")]
    return known.get(kind, assets)


def main():
    request = json.load(sys.stdin)
    out = Path(request["out"])
    for key, name in [("TRELLIS_SOURCE", "TRELLIS.2"), ("HY3D_SOURCE", "Hunyuan3D-2")]:
        sys.path.insert(0, str(os.getenv(key, SOURCES / name)))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch

    torch.set_num_threads(4)
    with torch.inference_mode():
        assets = execute(
            request["mode"], request["prompt"], request["paths"], out, request["seed"]
        )
        (out / "outputs.json").write_text(json.dumps(assets))


if __name__ == "__main__":
    main()
