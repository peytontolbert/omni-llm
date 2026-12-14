"""Image-to-mask and multiview workers. Models return predictions at input resolution."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from omni_llm.config import checkpoint_path


def mask_layers(image, masks, scores, labels, out):
    assets = []
    overlay = np.asarray(image).copy()
    records = []
    for i, (mask, score, label) in enumerate(
        zip(masks, scores, labels, strict=True), 1
    ):
        mask = np.asarray(mask, dtype=bool)
        name = f"instance-{i}.png"
        Image.fromarray(mask.astype("uint8") * 255).save(out / name)
        assets.append((name, f"{label} {i} · mask", "mask"))
        color = np.array(
            [72 + (71 * i) % 165, 68 + (123 * i) % 170, 75 + (49 * i) % 160]
        )
        overlay[mask] = 0.5 * overlay[mask] + 0.5 * color
        records.append(
            dict(label=label, score=float(score), pixels=int(mask.sum()), file=name)
        )
    Image.fromarray(overlay).save(out / "overlay.png")
    (out / "instances.json").write_text(json.dumps(records, indent=2))
    return [
        ("overlay.png", f"{len(records)} instances", "map"),
        *assets,
        ("instances.json", "Labels and scores", "file"),
    ]


def alpha_outputs(image, alpha, out):
    alpha = np.asarray(alpha).clip(0, 1)
    Image.fromarray(np.rint(alpha * 65535).astype(np.uint16)).save(out / "alpha.png")
    image.putalpha(Image.fromarray(np.rint(alpha * 255).astype(np.uint8)))
    image.save(out / "cutout.png")
    return [
        ("cutout.png", "Transparent cutout", "image"),
        ("alpha.png", "16-bit alpha", "file"),
    ]


def run(mode, prompt, paths, out, seed):
    path = Path(paths["image"])
    image = Image.open(path).convert("RGB")
    if mode == "segment":
        from omni_llm.reference.media.dense import sam_session, sam_objects

        ckpt = checkpoint_path("facebook/sam3.1/sam3.1_multiplex.pt")
        with sam_session(ckpt) as model:
            data = sam_objects(model, image, prompt)
        return mask_layers(
            image,
            data["masks"],
            data["object_scores"],
            [prompt] * len(data["masks"]),
            out,
        )
    if mode in ("matte", "parts"):
        from omni_llm.reference.media.sapiens_worker import predict

        if mode == "matte":
            return alpha_outputs(image, predict(image, "matting"), out)
        labels, confidence = predict(image, "seg")
        labels = Image.fromarray(labels)
        labels.save(out / "labels.png")
        Image.fromarray(np.rint(confidence * 65535).astype(np.uint16)).save(out / "confidence.png")
        preview = labels.convert("P")
        preview.putpalette(
            [
                v
                for i in range(256)
                for v in ((i * 73) % 256, (i * 109) % 256, (i * 151) % 256)
            ]
        )
        preview.convert("RGB").save(out / "parts.png")
        config_path = checkpoint_path("facebook/sapiens2-seg-0.4b/config.json")
        names = json.loads(config_path.read_text())["id2label"]
        (out / "classes.json").write_text(json.dumps(names, indent=2))
        return [
            ("parts.png", "Body parts", "map"),
            ("labels.png", "Class IDs", "file"),
            ("classes.json", "Body-part class names", "file"),
            ("confidence.png", "Confidence", "file"),
        ]
    if mode == "biref":
        from transformers import AutoModelForImageSegmentation
        from torchvision import transforms
        root = checkpoint_path("ZhengPeng7/BiRefNet")
        model = (
            AutoModelForImageSegmentation.from_pretrained(
                root, trust_remote_code=True, local_files_only=True
            )
            .eval()
            .cuda()
            .half()
        )
        prep = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        pred = model(prep(image)[None].cuda().half())[-1].float().sigmoid()
        alpha = torch.nn.functional.interpolate(
            pred, size=(image.height, image.width), mode="bilinear", align_corners=False
        )
        return alpha_outputs(image, alpha[0, 0].cpu().numpy(), out)
    if mode == "detect":
        from omni_llm.reference.media.detection_tool import detect

        masks, scores, labels = detect(image)
        return mask_layers(image, masks, scores, labels, out)
    if mode == "hunyuan":
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        views = {"front": Image.open(path).convert("RGBA")}
        for name in ("left", "back", "right"):
            if name in paths:
                views[name] = Image.open(paths[name]).convert("RGBA")
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(str(checkpoint_path("tencent/Hunyuan3D-2mv")), subfolder="hunyuan3d-dit-v2-mv", variant="fp16", use_safetensors=True)
        mesh = pipe(
            image=views,
            num_inference_steps=16,
            octree_resolution=256,
            generator=torch.Generator("cuda").manual_seed(seed),
        )[0]
        mesh.export(out / "object.glb")
        return [("object.glb", "Hunyuan3D mesh", "mesh")]
    raise ValueError(mode)
