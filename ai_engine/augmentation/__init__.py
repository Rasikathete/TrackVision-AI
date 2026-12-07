"""Training-time image & annotation augmentation engine using Albumentations.

IMPORTANT RESEARCH PRINCIPLE:
Augmentations (horizontal flip, scaling, brightness/contrast jitter, occlusion simulation)
are applied ONLY to training images and their ground-truth bounding boxes/annotations.
They are NEVER applied randomly to a live surveillance inference stream.
"""

from __future__ import annotations

import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ai_engine.config import AugmentationConfig

try:
    import albumentations as A
    ALBUMENTATIONS_AVAILABLE = True
except Exception:
    ALBUMENTATIONS_AVAILABLE = False


def build_training_augmentation_pipeline(config: AugmentationConfig):
    """Construct an Albumentations Compose pipeline with bounding box preservation."""
    if not ALBUMENTATIONS_AVAILABLE:
        return None

    transforms = []

    if config.horizontal_flip:
        transforms.append(A.HorizontalFlip(p=float(config.horizontal_flip_prob)))

    if config.scaling:
        limit = float(max(0.05, min(0.45, config.scale_limit)))
        transforms.append(
            A.RandomScale(scale_limit=limit, p=0.65)
        )

    # Brightness & contrast variation
    b_map = {"none": 0.0, "low": 0.12, "medium": 0.25, "high": 0.40}
    b_limit = b_map.get(config.brightness_variation, 0.0)
    c_limit = max(0.0, min(0.5, abs(float(config.contrast_adjustable) - 1.0) + (0.15 if b_limit > 0 else 0.0)))
    if b_limit > 0 or c_limit > 0.01:
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=b_limit,
                contrast_limit=c_limit,
                p=0.75,
            )
        )

    # Occlusion simulation (Cutout / CoarseDropout) to train occlusion-resilient detectors
    if config.occlusion_simulation:
        transforms.append(
            A.CoarseDropout(
                num_holes_range=(1, max(1, int(config.occlusion_max_holes))),
                hole_height_range=(18, 56),
                hole_width_range=(18, 56),
                fill=0,
                p=float(config.occlusion_prob),
            )
        )

    if not transforms:
        return None

    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["category_ids"],
            min_visibility=0.25,
        ),
    )


def apply_training_augmentation(
    image_bgr: np.ndarray,
    bboxes_xyxy: List[List[float]],
    category_ids: Optional[List[int]],
    config: AugmentationConfig,
) -> Tuple[np.ndarray, List[List[float]], List[int], Dict[str, object]]:
    """Apply configured training augmentations to an image and its bounding boxes.

    Uses Albumentations when available and falls back to deterministic OpenCV transforms.
    """
    h, w = image_bgr.shape[:2]
    if category_ids is None:
        category_ids = [1] * len(bboxes_xyxy)

    # Clamp input boxes inside image bounds
    clean_boxes: List[List[float]] = []
    clean_cats: List[int] = []
    for box, cat in zip(bboxes_xyxy, category_ids):
        x1, y1, x2, y2 = box
        x1 = max(0.0, min(float(w - 2), float(x1)))
        y1 = max(0.0, min(float(h - 2), float(y1)))
        x2 = max(x1 + 2.0, min(float(w), float(x2)))
        y2 = max(y1 + 2.0, min(float(h), float(y2)))
        clean_boxes.append([x1, y1, x2, y2])
        clean_cats.append(int(cat))

    rng = np.random.default_rng(config.seed)
    applied_ops: List[str] = []

    if ALBUMENTATIONS_AVAILABLE:
        np.random.seed(config.seed)
        pipeline = build_training_augmentation_pipeline(config)
        if pipeline is None:
            return image_bgr.copy(), clean_boxes, clean_cats, {"backend": "albumentations", "applied": []}

        result = pipeline(image=image_bgr, bboxes=clean_boxes, category_ids=clean_cats)
        aug_img = result["image"]
        # If RandomScale changed dimensions, resize back to original canvas for preview consistency
        if aug_img.shape[:2] != (h, w):
            sx = w / float(aug_img.shape[1])
            sy = h / float(aug_img.shape[0])
            aug_img = cv2.resize(aug_img, (w, h), interpolation=cv2.INTER_LINEAR)
            aug_boxes = [
                [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
                for b in result["bboxes"]
            ]
        else:
            aug_boxes = [list(map(float, b)) for b in result["bboxes"]]

        if config.horizontal_flip:
            applied_ops.append("HorizontalFlip")
        if config.scaling:
            applied_ops.append("RandomScale")
        if config.brightness_variation != "none" or abs(config.contrast_adjustable - 1.0) > 1e-3:
            applied_ops.append(f"BrightnessContrast({config.brightness_variation})")
        if config.occlusion_simulation:
            applied_ops.append("OcclusionCoarseDropout")

        return aug_img, aug_boxes, list(result["category_ids"]), {
            "backend": "albumentations",
            "applied": applied_ops,
        }

    # Pure OpenCV fallback
    aug_img = image_bgr.copy()
    aug_boxes = [list(b) for b in clean_boxes]

    if config.horizontal_flip and rng.random() < config.horizontal_flip_prob:
        aug_img = cv2.flip(aug_img, 1)
        aug_boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in aug_boxes]
        applied_ops.append("HorizontalFlip")

    if config.occlusion_simulation:
        for _ in range(config.occlusion_max_holes):
            hw = int(rng.integers(20, 56))
            hh = int(rng.integers(20, 56))
            ox = int(rng.integers(0, max(1, w - hw)))
            oy = int(rng.integers(0, max(1, h - hh)))
            aug_img[oy : oy + hh, ox : ox + hw] = 0
        applied_ops.append("OcclusionCoarseDropout")

    return aug_img, aug_boxes, clean_cats, {"backend": "opencv", "applied": applied_ops}
