"""Run one explicitly selected studio capability against its installed checkpoint tree."""
import gc
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from omni_llm.config import checkpoint_path, SOURCES as RUNTIME


def textured_mesh(image, out, seed):
    import o_voxel
    from trellis2.pipelines import Trellis2ImageTo3DPipeline as Pipeline, rembg

    root = checkpoint_path("microsoft/TRELLIS.2-4B")
    config = json.loads((root / "pipeline.json").read_text())
    args = config["args"]
    args["models"] = {key: str(checkpoint_path(name) if name.startswith("microsoft/") else root / name)
                      for key, name in args["models"].items() if "1024" not in key}
    args["image_cond_model"]["args"]["model_name"] = str(checkpoint_path("facebook/dinov3-vitl16-pretrain-lvd1689m"))
    with TemporaryDirectory() as tmp, patch.object(rembg, "BiRefNet", return_value=None):
        Path(tmp, "pipeline.json").write_text(json.dumps(config))
        pipe = Pipeline.from_pretrained(tmp)
    pipe.cuda()
    params = {"steps": 8}
    mesh = pipe.run(image.convert("RGB"), seed=seed, pipeline_type="512", preprocess_image=False,
                    sparse_structure_sampler_params=params, shape_slat_sampler_params=params,
                    tex_slat_sampler_params=params)[0]
    glb = o_voxel.postprocess.to_glb(vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
        coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
        aabb=[[-0.5]*3, [0.5]*3], decimation_target=20000, texture_size=512)
    glb.export(str(out / "object.glb"), extension_webp=True)


MAP_REPOS = {
    "metric": "hyden-mogev2-metric-point",
    "relative": "hyden-da2-relative-depth",
    "normal": "hyden-mogev2-surface-normal",
}


def map_checkpoint(mode):
    directory = checkpoint_path("facebook/" + MAP_REPOS[mode])
    paths = list(directory.glob("*.pth"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one checkpoint in {directory}. Run: omni-models fetch {mode}")
    return paths[0]


def render(mode, prompt, paths, out, seed):
    import torch
    from PIL import Image

    if mode in ("sound", "music", "speech", "separate"):
        from omni_llm.reference.media.audio_tools import run
        return run(mode, prompt, paths, out, seed)
    if mode in ("animate", "flf", "s2v"):
        from omni_llm.reference.media.video_tools import run
        with TemporaryDirectory(dir=out) as scratch:
            run(mode, prompt, paths, Path(scratch), seed)
            (Path(scratch) / "clip.mp4").replace(out / "clip.mp4")
        return
    if mode in ("video", "far"):
        from omni_llm.reference.media.wan_video import render as video
        return video(prompt, seed, out / "clip.mp4", paths["image"] if mode == "far" else None)
    if mode == "z-image":
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(
            checkpoint_path("Tongyi-MAI/Z-Image-Turbo"), torch_dtype=torch.bfloat16, local_files_only=True
        )
        pipe.enable_model_cpu_offload()
        image = pipe(prompt=prompt, width=512, height=512, num_inference_steps=9,
                     guidance_scale=0.0, generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        return image.save(out / "image.png")
    if mode == "image":
        from omni_llm.reference.media.dense import load_text
        from diffusers import Flux2KleinPipeline
        root = checkpoint_path("black-forest-labs/FLUX.2-klein-9B")
        encoder, tok = load_text(root)
        embedding = Flux2KleinPipeline._get_qwen3_prompt_embeds(encoder, tok, [prompt], max_sequence_length=128).cpu()
        del encoder, tok
        gc.collect()
        torch.cuda.empty_cache()
        pipe = Flux2KleinPipeline.from_pretrained(root, text_encoder=None, tokenizer=None,
                    torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
        image = pipe(prompt_embeds=embedding.cuda(), height=512, width=512, guidance_scale=1.0,
                     num_inference_steps=4, generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        return image.save(out / "image.png")
    if mode in ("parts", "matte", "segment", "biref", "hunyuan", "detect"):
        from omni_llm.reference.media.vision_tools import run
        return run(mode, prompt, paths, out, seed)
    image = Image.open(paths["image"]).convert("RGB")
    if mode in ("metric", "relative", "normal"):
        from omni_llm.reference.media.dense import predict_map
        return predict_map(mode, image, map_checkpoint(mode), out)
    if mode == "mesh":
        return textured_mesh(image, out, seed)
    if mode == "mask":
        from omni_llm.reference.media.dense import matte
        from omni_llm.reference.media.vision_tools import alpha_outputs
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        session = ort.InferenceSession(str(checkpoint_path("briaai/RMBG-2.0/onnx/model_fp16.onnx")), opts, providers=providers)
        return alpha_outputs(image, matte(session, image), out)
    if mode == "features":
        from transformers import AutoImageProcessor, AutoModel
        import numpy as np
        root = checkpoint_path("facebook/dinov3-vitl16-pretrain-lvd1689m")
        model = AutoModel.from_pretrained(root, local_files_only=True).eval().cuda()
        inputs = AutoImageProcessor.from_pretrained(root, local_files_only=True)(images=image, return_tensors="pt").to("cuda")
        tokens = model(**inputs).last_hidden_state[0, 1 + model.config.num_register_tokens:]
        h, w = inputs.pixel_values.shape[-2:]
        return np.save(out / "spatial-features.npy", tokens.reshape(h // model.config.patch_size, w // model.config.patch_size, -1).float().cpu().numpy())
    raise ValueError("Unknown capability")
