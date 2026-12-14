"""Example Studio configuration: local chat endpoint and a replacement image model."""

import os
from pathlib import Path

from omni_llm import Artifact, ChatCompletionsPlanner, OmniLLM, Specialist


def generate_image(prompt, inputs, output_dir, seed):
    import torch
    from diffusers import ZImagePipeline

    pipeline = ZImagePipeline.from_pretrained(
        Path(os.environ["IMAGE_CHECKPOINT"]),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    )
    pipeline.enable_model_cpu_offload()
    image = pipeline(
        prompt=prompt,
        width=512,
        height=512,
        num_inference_steps=9,
        guidance_scale=0.0,
        generator=torch.Generator("cpu").manual_seed(seed),
    ).images[0]
    target = output_dir / "image.png"
    image.save(target)
    return [Artifact(target, "Generated image", "image")]


def create():
    return OmniLLM(
        planner=ChatCompletionsPlanner(
            os.environ["LLM_BASE_URL"], os.environ["LLM_MODEL"]
        ),
        specialists={"image": Specialist("Z-Image Turbo", generate_image)},
    )
