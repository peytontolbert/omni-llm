import copy
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from omni_llm.config import MODELS, SOURCES as RUNTIME

def normalize_output(output, height, width):
    import numpy as np
    masks = np.asarray(output['out_binary_masks'])
    ids = np.asarray(output['out_obj_ids'])
    scores = np.asarray(output['out_probs'], dtype=np.float32)
    boxes = np.asarray(output['out_boxes_xywh'], dtype=np.float32)
    n = len(ids)
    if masks.shape != (n, height, width) or masks.dtype != np.bool_:
        raise ValueError('SAM3.1 returned a non-native or non-binary mask')
    if ids.shape != (n,) or ids.dtype.kind not in 'iu' or len(set(ids.tolist())) != n:
        raise ValueError('invalid or duplicated object IDs')
    if scores.shape != (n,) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('invalid object confidence')
    if boxes.shape != (n, 4) or not np.isfinite(boxes).all():
        raise ValueError('invalid normalized boxes')
    return {'masks': masks, 'object_ids': ids.astype(np.int64),
            'object_scores': scores, 'boxes_xywh_normalized': boxes}

def patch_session_init(model):
    """Upstream base handler passes a default that multiplex does not implement."""
    import inspect
    original = model.init_state
    if 'offload_state_to_cpu' in inspect.signature(original).parameters:
        return []
    def init_state(*args, offload_state_to_cpu=False, **kwargs):
        if offload_state_to_cpu:
            raise NotImplementedError('SAM3.1 multiplex does not support state CPU offload')
        return original(*args, **kwargs)
    model.init_state = init_state
    return ['multiplex_init_state_drop_unsupported_false_offload']
def load_model(mode, path):
    root = Path(os.environ.get("METADEPTH_SOURCE", RUNTIME / "metadepth"))
    sys.path.insert(0, str(root.parent))
    from metadepth.mogev2 import HyDenMoGe, MODEL_CONFIGS
    from metadepth.da2 import HyDenDepthAnything

    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if mode == "relative":
        model = HyDenDepthAnything(encoder="vitl")
        # The local DA2 release uses the original MetaNet layer labels. The
        # open implementation stores conv/norm as Sequential entries 0/1.
        converted = {}
        for key, value in state.items():
            if key.startswith("metanet_encoder.metanet."):
                key = re.sub(
                    r"^metanet_encoder\.metanet\.(stage\d+)\.layer_(\d+)\.",
                    r"cnn_encoder.\1.\2.",
                    key,
                )
                key = key.replace(".conv.", ".0.").replace(".norm.", ".1.")
            if key in converted:
                raise ValueError(f"duplicate converted DA2 key {key}")
            converted[key] = value
        state = converted
    else:
        cfg = copy.deepcopy(MODEL_CONFIGS["vitl_dinov2"])
        for head in (
            ["normal_head"]
            if mode == "metric"
            else ["points_head", "mask_head", "scale_head"]
        ):
            cfg.pop(head)
        model = HyDenMoGe(**cfg, vit_internal_resolution=(518, 518))
    # The OSS DINO backbone omits its masked-pretraining token in evaluation.
    backbone = model.pretrained if mode == "relative" else model.encoder.backbone
    mask_key = (
        "pretrained.mask_token" if mode == "relative" else "encoder.backbone.mask_token"
    )
    if mask_key in state and not hasattr(backbone, "mask_token"):
        backbone.register_buffer("mask_token", torch.empty_like(state[mask_key]))
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(os.environ.get("OMNI_MAP_DEVICE", "cuda")).eval(), path

@contextmanager
def sam_session(checkpoint_path):
    sys.path.insert(0, str(os.environ.get("SAM3_SOURCE", RUNTIME / "sam3")))
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=str(checkpoint_path),
        use_fa3=False,
        use_rope_real=False,
        compile=False,
        warm_up=False,
        async_loading_frames=False,
    )
    try:
        patch_session_init(predictor.model)
        # Confirming a track across several frames is undefined for one photograph.
        predictor.model.masklet_confirmation_enable = False
        predictor.model.hotstart_delay = 0
        original = torch.load(
            checkpoint_path, map_location="cpu", mmap=True, weights_only=True
        )
        if set(predictor.model.state_dict()) != set(original.get("model", original)):
            raise ValueError("incomplete SAM3.1 image predictor checkpoint")
        del original
        yield predictor
    finally:
        predictor.bf16_context.__exit__(None, None, None)

def sam_objects(predictor, rgb, text):


    session = predictor.handle_request(
        dict(type="start_session", resource_path=[rgb], offload_video_to_cpu=True)
    )["session_id"]
    try:
        row = predictor.handle_request(
            dict(type="add_prompt", session_id=session, frame_index=0, text=text)
        )
        return normalize_output(row["outputs"], rgb.height, rgb.width)
    finally:
        predictor.handle_request(dict(type="close_session", session_id=session))
def matte(session, rgb):
    x = (
        np.asarray(
            rgb.resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32
        )
        / 255
    )
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    (a,) = session.run(
        ["alphas"], {"pixel_values": np.ascontiguousarray(x.transpose(2, 0, 1)[None])}
    )
    a = a[0, 0]
    if not np.isfinite(a).all():
        raise ValueError("nonfinite matte")
    return np.clip(
        np.asarray(Image.fromarray(a).resize(rgb.size, Image.Resampling.BILINEAR)), 0, 1
    )
def load_text(root):
    from transformers import AutoConfig, AutoTokenizer, Qwen3Model
    import os

    config = AutoConfig.from_pretrained(root / "text_encoder")
    config.num_hidden_layers = 28
    config.layer_types = config.layer_types[:28]
    default_device = (
        "cuda:0"
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 18 * 2**30
        else "cpu"
    )
    model = Qwen3Model.from_pretrained(
        root / "text_encoder",
        config=config,
        dtype=torch.bfloat16,
        device_map={"": os.environ.get("OMNI_TEXT_DEVICE", default_device)},
    ).eval()
    return model, AutoTokenizer.from_pretrained(root / "tokenizer")

def predict_map(mode, rgb, path, out):
    from torch.nn import functional as F

    w, h = rgb.size
    H, W = [max(14, round(d * 518 / max(w, h) / 14) * 14) for d in (h, w)]
    im = (
        torch.from_numpy(np.array(rgb.resize((W, H), Image.Resampling.LANCZOS)))
        .permute(2, 0, 1)
        .float()
        .div(255)[None]
    )
    model, _ = load_model(mode, path)
    im = im.to(next(model.parameters()).device)
    if mode == "metric":
        raw = model(im, return_mask_and_scale=True)
        scale = raw["metric_scale"].reshape(-1)[0]
        points, z, kn, mask = model._recover_intrinsics(
            raw["points"], raw["mask"] > 0.5, None, W / H
        )
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError(f"invalid predicted metric scale {scale.item()}")
        depth = (
            F.interpolate((z * scale)[:, None], (h, w), mode="nearest")[0, 0].cpu().numpy()
        )
        valid = (
            F.interpolate(mask[:, None].float(), (h, w), mode="nearest")[0, 0].cpu().numpy()
            > 0
        )
        k = kn[0].cpu().numpy().copy()
        k[0, :] *= w
        k[1, :] *= h
        yy, xx = np.indices((h, w), dtype=np.float32)
        xyz = np.stack(
            ((xx - k[0, 2]) * depth / k[0, 0], (yy - k[1, 2]) * depth / k[1, 1], depth),
            axis=-1,
        )
        valid &= np.isfinite(xyz).all(-1) & (depth > 0)
        np.savez_compressed(out / "geometry.npz", xyz=xyz, depth_m=depth, valid=valid, intrinsics=k)
    elif mode == "normal":
        n = model(im)["normal"].permute(0, 3, 1, 2)
        n = (
            F.normalize(
                F.interpolate(n, (h, w), mode="bilinear", align_corners=False), dim=1
            )[0]
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        np.save(out / "normals.npy", n)
        Image.fromarray(((n.clip(-1, 1) + 1) * 127.5).astype("uint8")).save(out / "normals.png")
    else:
        norm = (
            im - im.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / im.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        relative = model(norm)
        if isinstance(relative, (tuple, list)):
            relative = relative[0]
        relative = (
            F.interpolate(
                relative.reshape(1, 1, H, W), (h, w), mode="bilinear", align_corners=False
            )[0, 0]
            .cpu()
            .numpy()
        )
        np.save(out / "relative-depth.npy", relative)
        lo, hi = np.percentile(relative, [1, 99])
        Image.fromarray(((relative-lo)/max(hi-lo,1e-8)*255).clip(0,255).astype("uint8")).save(out / "depth.png")
