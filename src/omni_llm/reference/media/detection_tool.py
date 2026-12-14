"""Run the upstream PE spatial ViTDet Mask R-CNN COCO model."""

import os
import sys
import torch
import numpy as np
from omni_llm.config import checkpoint_path, SOURCES as RUNTIME


def detect(image):
    source = RUNTIME / "perception_models/apps/detection"
    sys.path.insert(0, str(source))
    if os.getenv("DETECTRON2_SOURCE"):
        sys.path.insert(0, os.environ["DETECTRON2_SOURCE"])
    from detectron2.config import LazyConfig, instantiate
    from detectron2.data import MetadataCatalog, transforms

    cfg = LazyConfig.load(
        str(source / "projects/ViTDet/configs/COCO/mask_rcnn_PEspatial_G_coco36ep.py")
    )
    model = instantiate(cfg.model).eval()
    checkpoint = torch.load(
        checkpoint_path("facebook/PE-Detection/mask_rcnn_PEspatial_G_coco36ep.pth"),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    model.load_state_dict(checkpoint["model"], strict=True, assign=True)
    del checkpoint
    model.cuda()
    rgb = np.asarray(image)
    resize = transforms.ResizeShortestEdge([1024, 1024], 1024)
    tensor = torch.as_tensor(
        np.ascontiguousarray(
            resize.get_transform(rgb).apply_image(rgb).transpose(2, 0, 1)
        )
    ).cuda()
    pred = model([dict(image=tensor, height=image.height, width=image.width)])[0][
        "instances"
    ].to("cpu")
    pred = pred[pred.scores >= 0.5]
    classes = MetadataCatalog.get("coco_2017_val").thing_classes
    return (
        pred.pred_masks.numpy(),
        pred.scores.tolist(),
        [classes[int(i)] for i in pred.pred_classes],
    )
