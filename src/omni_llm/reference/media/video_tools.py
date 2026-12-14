"""Launch local LightX2V pipelines using the actual conditioning for each task."""

import json
import os
import sys
import subprocess
from pathlib import Path
from omni_llm.config import checkpoint_path, SOURCES as RUNTIME


def mux_audio(video, audio, output):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(video),
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )


def run(mode, prompt, paths, out, seed):
    source = Path(os.getenv("LIGHTX2V_SOURCE", str(RUNTIME / "LightX2V")))
    cls, task, config_name = {
        "flf": ("wan2.2_moe_distill", "flf2v", "wan_distill_moe_flf2v_int8"),
        "animate": ("wan2.2_animate", "animate", "wan_animate"),
        "s2v": ("wan2.2_s2v", "s2v", "wan_s2v"),
    }[mode]
    cfg = json.loads((source / "configs/wan22" / (config_name + ".json")).read_text())
    cfg.update(
        cpu_offload=True,
        offload_granularity="block",
        t5_cpu_offload=True,
        vae_cpu_offload=False,
        self_attn_1_type="torch_sdpa",
        cross_attn_1_type="torch_sdpa",
        cross_attn_2_type="torch_sdpa",
    )
    if mode == "flf":
        distill = checkpoint_path("lightx2v/Wan2.2-Distill-Models")
        model = out / "wan"
        model.mkdir()
        encoder = checkpoint_path("Wan-AI/Wan2.2-Animate-14B")
        for name, src in {
            "config.json": distill / "config.json",
            "google": encoder / "google",
            "Wan2.1_VAE.pth": encoder / "Wan2.1_VAE.pth",
            "models_t5_umt5-xxl-enc-bf16.pth": encoder
            / "models_t5_umt5-xxl-enc-bf16.pth",
        }.items():
            (model / name).symlink_to(src.resolve(strict=True))
        for level in ("low", "high"):
            prefix = f"wan2.2_i2v_A14b_{level}_noise_int8_lightx2v_4step"
            singles = sorted(distill.glob(prefix + "*.safetensors"))
            if singles:
                checkpoint = singles[0]
            else:
                dirs = sorted(distill.glob(prefix + "*split"))
                if not dirs or len(list(dirs[0].glob("block_*.safetensors"))) != 40:
                    raise FileNotFoundError(
                        f"Incomplete Wan2.2 {level}-noise checkpoint"
                    )
                checkpoint = dirs[0]
            cfg[level + "_noise_quantized_ckpt"] = str(checkpoint)
        cfg.update(
            t5_quantized=False,
            target_video_length=33,
            target_height=320,
            target_width=576,
        )
        args = ["--image_path", paths["image"], "--last_frame_path", paths["end"]]
    elif mode == "animate":
        model = checkpoint_path("Wan-AI/Wan2.2-Animate-14B")
        from decord import VideoReader

        pose, face = (VideoReader(paths[k]) for k in ("pose", "face"))
        fps = pose.get_avg_fps()
        if (
            not fps > 0
            or abs(face.get_avg_fps() - fps) > 0.01
            or len(pose) != len(face)
        ):
            raise ValueError(
                "Pose and face clips must have matching frame counts and frame rates."
            )
        h, w = pose[0].shape[:2]
        del pose, face
        scale = min(1.0, (320 * 512 / (h * w)) ** 0.5)
        cfg.update(
            fps=fps,
            auto_target_shape=False,
            target_video_length=33,
            target_height=max(16, int(h * scale) // 16 * 16),
            target_width=max(16, int(w * scale) // 16 * 16),
            refert_num=1,
            adapter_attn_type="torch_sdpa",
            infer_steps=12,
        )
        args = [
            "--src_ref_images",
            paths["image"],
            "--src_pose_path",
            paths["pose"],
            "--src_face_path",
            paths["face"],
        ]
    else:
        model = checkpoint_path("Wan-AI/Wan2.2-S2V-14B")
        # This checkout expects a torch dtype object here. An omitted override
        # uses the same BF16 dtype as the Wan model and its VAE inputs.
        cfg.pop("vae_dtype", None)
        cfg.update(num_repeat=None, max_area=320 * 576, infer_steps=12)
        args = ["--image_path", paths["image"], "--audio_path", paths["audio"]]
    config = out / "config.json"
    config.write_text(json.dumps(cfg))
    env = dict(
        os.environ,
        PATH=os.environ.get("PATH", os.defpath)
        + os.pathsep
        + str(Path(sys.executable).parent),
        PYTHONPATH=str(source) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        DTYPE="BF16",
        SENSITIVE_LAYER_DTYPE="None",
        TOKENIZERS_PARALLELISM="false",
        MOONCAKE_CONFIG_PATH=str(source / "configs/mooncake_config.json"),
    )
    entry = (
        [str(Path(__file__).with_name("wan_s2v.py"))]
        if mode == "s2v"
        else ["-m", "lightx2v.infer"]
    )
    clip = out / "clip.mp4"
    rendered = out / "rendered.mp4" if mode == "s2v" else clip
    subprocess.run(
        [
            sys.executable,
            *entry,
            "--task",
            task,
            "--model_cls",
            cls,
            "--model_path",
            str(model),
            "--config_json",
            str(config),
            "--seed",
            str(seed),
            "--prompt",
            prompt,
            *map(str, args),
            "--save_result_path",
            str(rendered),
        ],
        cwd=source,
        env=env,
        check=True,
    )
    if mode == "s2v":
        mux_audio(rendered, paths["audio"], clip)
        rendered.unlink()
    return [("clip.mp4", "Wan2.2 video", "video")]
