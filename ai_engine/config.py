"""Configuration schemas for preprocessing, augmentation, detection, tracking, and experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional, Tuple


ResizePreset = Literal["native", "640x640", "640x360", "1280x720", "416x416"]
BrightnessLevel = Literal["none", "low", "medium", "high"]
NoiseMethod = Literal["gaussian", "bilateral", "nlm"]


@dataclass
class PreprocessingConfig:
    """Inference-time deterministic preprocessing applied consistently to incoming video frames."""

    resize_preset: ResizePreset = "640x360"
    normalization: bool = True
    noise_reduction: bool = False
    noise_method: NoiseMethod = "bilateral"
    clahe_contrast: bool = False
    contrast_factor: float = 1.0  # 0.5 to 2.0
    brightness_delta: float = 0.0  # -60 to +60
    gamma: float = 1.0  # <1.0 brightens low-light, >1.0 darkens

    def target_size(self) -> Optional[Tuple[int, int]]:
        mapping = {
            "native": None,
            "640x640": (640, 640),
            "640x360": (640, 360),
            "1280x720": (1280, 720),
            "416x416": (416, 416),
        }
        return mapping.get(self.resize_preset)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AugmentationConfig:
    """Training-time augmentation applied ONLY to training images & annotations (never live feed)."""

    horizontal_flip: bool = False
    horizontal_flip_prob: float = 0.5
    scaling: bool = False
    scale_limit: float = 0.2
    brightness_variation: BrightnessLevel = "none"
    contrast_adjustable: float = 1.0  # 0.0 (none) to 0.5 (strong)
    occlusion_simulation: bool = False
    occlusion_prob: float = 0.4
    occlusion_max_holes: int = 3
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrackingConfig:
    """Detector and DeepSORT tracker parameters."""

    detector_backend: Literal["yolov8n", "hog", "hybrid"] = "hybrid"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    max_age: int = 20  # frames to keep occluded track alive via Kalman prediction
    n_init: int = 2
    max_cosine_distance: float = 0.35
    max_iou_distance: float = 0.72
    appearance_weight: float = 0.45

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExperimentProfile:
    """Named research experiment configuration (E1..E7 or custom)."""

    code: str
    name: str
    description: str
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "description": self.description,
            "preprocessing": self.preprocessing.to_dict(),
            "augmentation": self.augmentation.to_dict(),
            "tracking": self.tracking.to_dict(),
        }
