"""Isolated inference-only loading of upstream Sapiens2. No training-runner imports."""
from pathlib import Path
import importlib
import runpy
import sys
import types

import os
from omni_llm.config import checkpoint_path, SOURCES as RUNTIME

SOURCE=Path(os.environ.get('SAPIENS2_SOURCE', RUNTIME / 'sapiens2'))
TASKS={
 'matting':('configs/matting/gss_p3m_metasim/sapiens2_1b_matting_gss_p3m_metasim-1024x768.py',checkpoint_path('facebook/sapiens2-matting-1b/sapiens2_1b_matting.safetensors')),
 'seg':('configs/seg/shutterstock_goliath/sapiens2_0.4b_seg_shutterstock_goliath-1024x768.py',checkpoint_path('facebook/sapiens2-seg-0.4b/sapiens2_0.4b_seg.safetensors'))}

def source_imports(task):
 # Real upstream leaf modules, selectively imported in a fresh subprocess.
 # Package __init__ eagerly imports training-only accelerate APIs unavailable in ai.
 paths={'sapiens':SOURCE/'sapiens','sapiens.engine':SOURCE/'sapiens/engine','sapiens.engine.models':SOURCE/'sapiens/engine/models','sapiens.backbones':SOURCE/'sapiens/backbones','sapiens.dense':SOURCE/'sapiens/dense','sapiens.dense.models':SOURCE/'sapiens/dense/src/models'}
 for name,p in list(paths.items()):
  if name=='sapiens.dense.models':
   for sub in ['heads','core','losses']:paths[name+'.'+sub]=p/sub
 for name,p in paths.items():
  if name in sys.modules:raise RuntimeError('Sapiens worker must run in an isolated process')
  m=types.ModuleType(name);m.__path__=[str(p)];m.__package__=name;sys.modules[name]=m
 base=importlib.import_module('sapiens.engine.models.base_model')
 sys.modules['sapiens.engine.models'].BaseModel=base.BaseModel
 importlib.import_module('sapiens.backbones.sapiens2')
 importlib.import_module(f'sapiens.dense.models.losses.{task}_loss')
 importlib.import_module(f'sapiens.dense.models.heads.{task}_head')
 importlib.import_module(f'sapiens.dense.models.core.{task}_estimator')
 from sapiens.registry import MODELS
 return MODELS

def predict(image, task):
    import cv2
    import numpy as np
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file

    config, checkpoint = TASKS[task]
    registry = source_imports(task)
    cfg = runpy.run_path(str(SOURCE / "sapiens/dense" / config))
    cfg["model"]["backbone"].pop("init_cfg", None)
    model = registry.build(cfg["model"])
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True, assign=True)
    model.eval().cuda()
    width, height = image.size
    interpolation = cv2.INTER_AREA if width > 768 else (cv2.INTER_LINEAR if task == "matting" else cv2.INTER_CUBIC)
    resized = cv2.resize(np.asarray(image), (768, 1024), interpolation=interpolation)
    pixels = torch.from_numpy(resized).cuda().float().permute(2, 0, 1)[None]
    mean = pixels.new_tensor(cfg["data_preprocessor"]["mean"])[None, :, None, None]
    std = pixels.new_tensor(cfg["data_preprocessor"]["std"])[None, :, None, None]
    with torch.inference_mode():
        output = F.interpolate(model((pixels - mean) / std), (height, width), mode="bilinear", align_corners=False)
        if not torch.isfinite(output).all():
            raise ValueError("Sapiens2 produced nonfinite predictions")
        if task == "matting":
            return output[0, 3].float().clamp(0, 1).cpu().numpy()
        confidence, labels = output.softmax(1)[0].max(0)
        return labels.byte().cpu().numpy(), confidence.float().cpu().numpy()
