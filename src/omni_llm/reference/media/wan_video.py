"""Use the locally stored bidirectional Wan2.1 AnyFlow text-to-video weights."""

from pathlib import Path
from omni_llm.config import checkpoint_path, SOURCES as RUNTIME
import os
import sys
import torch


@torch.inference_mode()
def render(prompt, seed, path, source_image=None):
    source = Path(
        os.getenv("ANYFLOW_SOURCE", str(RUNTIME / "AnyFlow/AnyFlow1.0"))
    )
    sys.path.insert(0, str(source))
    from anyflow.pipelines.pipeline_wan_anyflow import WanAnyFlowPipeline
    from anyflow.models.transformer_far_wan_model import FAR_Wan_Transformer3DModel
    from anyflow.schedulers.scheduling_flowmap_euler_discrete import (
        FlowMapDiscreteScheduler,
    )
    from diffusers import AutoencoderKLWan
    from diffusers.utils import export_to_video
    from transformers import AutoTokenizer, UMT5EncoderModel

    if source_image:
        from anyflow.pipelines.pipeline_far_wan_anyflow import FARWanAnyFlowPipeline

        pipeline_cls = FARWanAnyFlowPipeline
        ckpt = Path(
            os.getenv(
                "OMNI_WAN_I2V_MODEL", str(checkpoint_path("nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers"))
            )
        )
    else:
        pipeline_cls = WanAnyFlowPipeline
        ckpt = Path(
            os.getenv(
                "OMNI_WAN_MODEL", str(checkpoint_path("nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers"))
            )
        )
    dt = torch.bfloat16
    opts = {"local_files_only": True}
    print("Loading local Wan components", flush=True)
    # Construct the upstream classes explicitly. Hub component names predate the source rename.
    tok = AutoTokenizer.from_pretrained(ckpt / "tokenizer", **opts)
    enc = UMT5EncoderModel.from_pretrained(ckpt / "text_encoder", dtype=dt, **opts)
    den, info = FAR_Wan_Transformer3DModel.from_pretrained(
        ckpt / "transformer", torch_dtype=dt, output_loading_info=True, **opts
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError("Wan checkpoint did not load exactly: " + str(info)[:1000])
    vae = AutoencoderKLWan.from_pretrained(ckpt / "vae", torch_dtype=dt, **opts)
    vae.enable_tiling()
    sched = FlowMapDiscreteScheduler.from_pretrained(ckpt / "scheduler", **opts)
    pipe = pipeline_cls(
        tokenizer=tok, text_encoder=enc, transformer=den, vae=vae, scheduler=sched
    )
    # Compute the prompt on CPU so the text encoder and denoiser need not coexist on the GPU.
    from anyflow.pipelines.pipeline_wan_anyflow import prompt_clean
    length = min(512, len(tok(prompt_clean(prompt), add_special_tokens=True).input_ids))
    emb = pipe._get_t5_prompt_embeds([prompt], max_sequence_length=length, device=torch.device("cpu"), dtype=dt)
    emb = torch.nn.functional.pad(emb, (0, 0, 0, 512 - length))
    pipe.register_modules(text_encoder=None)
    del enc
    den.to("cuda")
    vae.to("cuda")
    assert pipe._execution_device.type == "cuda"
    width, height = (576, 320) if source_image else (832, 480)
    kwargs = {}
    if source_image:
        from PIL import Image, ImageOps
        from torchvision.transforms.functional import to_tensor

        with Image.open(source_image) as im:
            frame = ImageOps.pad(
                im.convert("RGB"),
                (width, height),
                method=Image.Resampling.LANCZOS,
                color="#242424",
            )
        kwargs["context_sequence"] = {"raw": to_tensor(frame)[None, None]}

    frames = pipe(
        prompt_embeds=emb.cuda(),
        height=height,
        width=width,
        num_frames=(
            1 + 4 * (sum(den.config.chunk_partition) - 1) if source_image else 33
        ),
        num_inference_steps=4,
        guidance_scale=1.0,
        generator=torch.Generator("cuda").manual_seed(seed),
        output_type="pil",
        **kwargs,
    ).frames[0]
    export_to_video(frames, str(path), fps=16)
