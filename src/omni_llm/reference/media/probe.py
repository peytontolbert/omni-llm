"""Check the local interpreter, CUDA and selected specialist prerequisites before downloading."""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from omni_llm.config import SOURCES as RUNTIME

PACKAGES = {
    "z-image": "transformers diffusers accelerate safetensors",
    "image": "transformers diffusers accelerate", "video": "transformers diffusers imageio",
    "far": "transformers diffusers imageio", "flf": "transformers diffusers",
    "animate": "transformers diffusers decord", "s2v": "transformers diffusers",
    "hunyuan": "diffusers trimesh", "mesh": "o_voxel flex_gemm nvdiffrast transformers",
    "features": "transformers", "segment": "torchvision", "detect": "detectron2 torchvision",
    "parts": "cv2 safetensors", "matte": "cv2 safetensors", "relative": "torchvision",
    "metric": "torchvision", "normal": "torchvision", "mask": "onnxruntime",
    "biref": "torchvision transformers timm kornia", "music": "transformers sentencepiece soundfile",
    "sound": "transformers encodec omegaconf accelerate soundfile",
    "separate": "transformers torchaudio accelerate soundfile", "speech": "f5_tts vocos soundfile",
}
# Check source files used by the worker, including code loaded outside the Python package path.
SOURCES = {
    "video": [("ANYFLOW_SOURCE","AnyFlow/AnyFlow1.0","anyflow")],
    "flf": [("LIGHTX2V_SOURCE","LightX2V","configs/wan22")],
    "hunyuan": [("HY3D_SOURCE","Hunyuan3D-2","hy3dgen")],
    "mesh": [("TRELLIS_SOURCE","TRELLIS.2","trellis2")],
    "segment": [("SAM3_SOURCE","sam3","sam3")],
    "detect": [(None,"perception_models","apps/detection")],
    "parts": [("SAPIENS2_SOURCE","sapiens2","sapiens/dense")],
    "relative": [("METADEPTH_SOURCE","metadepth","da2")],
    "separate": [(None,"sam-audio","sam_audio"),(None,"dacvae","dacvae"),(None,"perception_models","core")],
}
for name, base in {"far":"video","animate":"flf","s2v":"flf","matte":"parts","metric":"relative","normal":"relative"}.items():
    SOURCES[name] = SOURCES[base]


def check(mode):
    missing = []
    if mode == "detect" and os.getenv("DETECTRON2_SOURCE"):
        sys.path.insert(0, os.environ["DETECTRON2_SOURCE"])
    for name in ("torch PIL numpy " + PACKAGES[mode]).split():
        if importlib.util.find_spec(name) is None:
            missing.append(name)
    if "torch" not in missing and mode != "mask":
        import torch
        if not torch.cuda.is_available():
            missing.append("a CUDA-enabled PyTorch device")
    if mode == "z-image" and not missing:
        if sys.platform != "linux":
            sys.exit("This image package currently supports Linux with NVIDIA CUDA.")
        from diffusers import ZImagePipeline  # noqa: F401
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            sys.exit("This image package needs a GPU with native bfloat16 support.")
        if torch.cuda.mem_get_info()[0] < 16 * 1024**3:
            sys.exit("This image package needs 16 GiB of free GPU memory. Close GPU-heavy apps and check again.")
    for variable, folder, child in SOURCES.get(mode, []):
        root = Path(os.getenv(variable, RUNTIME / folder)) if variable else RUNTIME / folder
        if not (root / child).exists():
            missing.append(str(root / child))
    if mode in ("metric",) and importlib.util.find_spec("trimesh") is None:
        missing.append("trimesh")
    if mode == "s2v" and not (shutil.which("ffmpeg") or (Path(sys.executable).parent / "ffmpeg").is_file()):
        missing.append("FFmpeg")
    if missing:
        sys.exit("Missing requirements: " + ", ".join(missing))
