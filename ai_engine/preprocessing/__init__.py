"""Inference-time deterministic image preprocessing & intelligent scene environment analyzer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ai_engine.config import PreprocessingConfig


@dataclass
class EnvironmentDiagnosis:
    """Result of analyzing video frame characteristics for adaptive preprocessing."""

    condition: str  # "low_light" | "crowded" | "noisy" | "normal"
    mean_brightness: float
    contrast_std: float
    noise_score: float
    blur_laplacian: float
    estimated_crowd_density: str  # "low" | "moderate" | "high"
    recommended_profile: str  # "E2" | "E6" | "E7"
    reasoning: str

    def to_dict(self) -> dict:
        return asdict(self)


def preprocess_frame(
    frame: np.ndarray,
    config: PreprocessingConfig,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Apply deterministic inference-time preprocessing to a BGR video frame.

    Returns:
        processed_bgr: uint8 BGR image ready for detector/tracker and visualization.
        scale_xy: (sx, sy) scaling factors from original frame to processed frame.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Empty frame passed to preprocess_frame")

    orig_h, orig_w = frame.shape[:2]
    img = frame.copy()

    # 1. Resizing to standard dimensions (if configured)
    target = config.target_size()
    if target is not None and (orig_w, orig_h) != target:
        img = cv2.resize(img, target, interpolation=cv2.INTER_LINEAR)

    proc_h, proc_w = img.shape[:2]
    scale_xy = (proc_w / float(orig_w), proc_h / float(orig_h))

    # 2. Noise reduction (before contrast enhancement so noise isn't amplified)
    if config.noise_reduction:
        if config.noise_method == "gaussian":
            img = cv2.GaussianBlur(img, (5, 5), 0.8)
        elif config.noise_method == "nlm":
            img = cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 15)
        else:  # bilateral preserves edges/silhouettes for person detection
            img = cv2.bilateralFilter(img, d=5, sigmaColor=45, sigmaSpace=45)

    # 3. Gamma / brightness / contrast adjustment (deterministic photometric prep)
    if abs(config.gamma - 1.0) > 1e-3:
        inv_gamma = 1.0 / max(config.gamma, 0.1)
        table = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
            dtype=np.uint8,
        )
        img = cv2.LUT(img, table)

    if config.clahe_contrast:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        lab = cv2.merge((l_ch, a_ch, b_ch))
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if abs(config.contrast_factor - 1.0) > 1e-3 or abs(config.brightness_delta) > 1e-3:
        img = cv2.convertScaleAbs(
            img,
            alpha=float(config.contrast_factor),
            beta=float(config.brightness_delta),
        )

    # 4. Fast C++ SIMD dynamic range normalization (preserves contrast, lifts low-light)
    if config.normalization:
        mean_luma = float(cv2.mean(img)[0] + cv2.mean(img)[1] + cv2.mean(img)[2]) / 3.0
        if mean_luma < 95.0:
            gain = min(1.85, 105.0 / max(mean_luma, 18.0))
            img = cv2.convertScaleAbs(img, alpha=gain, beta=4.0)
        else:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

    return img, scale_xy


def normalize_tensor_for_model(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 frame to RGB float32 normalized tensor [0, 1] with ImageNet stats."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return (rgb - mean) / std


def analyze_video_environment(
    frames: list[np.ndarray],
    avg_detected_people: Optional[float] = None,
) -> EnvironmentDiagnosis:
    """Inspect sample video frames to classify scene condition and recommend a profile.

    Conditions:
      - low_light: mean luminance < 75
      - noisy: high high-frequency residual variance relative to edge energy
      - crowded: average detected people >= 8 (or high vertical-edge/foreground density)
      - normal: well-lit, clean, low/moderate occupancy
    """
    if not frames:
        return EnvironmentDiagnosis(
            condition="normal",
            mean_brightness=128.0,
            contrast_std=45.0,
            noise_score=4.0,
            blur_laplacian=150.0,
            estimated_crowd_density="moderate",
            recommended_profile="E6",
            reasoning="Default profile E6 balances accuracy and throughput for standard scenes.",
        )

    brightness_vals = []
    contrast_vals = []
    noise_vals = []
    lap_vals = []
    fg_ratios = []

    prev_gray = None
    for frame in frames[:12]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness_vals.append(float(np.mean(gray)))
        contrast_vals.append(float(np.std(gray)))

        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_vals.append(float(lap.var()))

        # Estimate sensor noise only on flat/low-gradient regions so crisp edges aren't misread as noise
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)
        flat_mask = grad_mag < 35.0
        denoised = cv2.medianBlur(gray, 3)
        residual = np.abs(gray.astype(np.float32) - denoised.astype(np.float32))
        if np.any(flat_mask):
            noise_vals.append(float(np.mean(residual[flat_mask]) * 1.48))
        else:
            noise_vals.append(float(np.mean(residual) * 1.48))

        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            fg_ratios.append(float(np.mean(diff > 18)))
        prev_gray = gray

    mean_b = float(np.mean(brightness_vals))
    mean_c = float(np.mean(contrast_vals))
    mean_n = float(np.mean(noise_vals))
    mean_lap = float(np.mean(lap_vals))
    motion_ratio = float(np.mean(fg_ratios)) if fg_ratios else 0.04

    if avg_detected_people is not None:
        if avg_detected_people >= 8:
            crowd_density = "high"
        elif avg_detected_people >= 4:
            crowd_density = "moderate"
        else:
            crowd_density = "low"
    else:
        crowd_density = "high" if motion_ratio > 0.09 else ("moderate" if motion_ratio > 0.03 else "low")

    if mean_b < 78.0:
        return EnvironmentDiagnosis(
            condition="low_light",
            mean_brightness=round(mean_b, 2),
            contrast_std=round(mean_c, 2),
            noise_score=round(mean_n, 2),
            blur_laplacian=round(mean_lap, 2),
            estimated_crowd_density=crowd_density,
            recommended_profile="E7",
            reasoning=(
                f"Low ambient luminance detected ({mean_b:.1f}/255). Recommend E7 "
                "(CLAHE contrast enhancement + bilateral noise reduction + normalization) "
                "to recover dark pedestrian silhouettes without amplifying sensor grain."
            ),
        )

    if mean_n > 8.5:
        return EnvironmentDiagnosis(
            condition="noisy",
            mean_brightness=round(mean_b, 2),
            contrast_std=round(mean_c, 2),
            noise_score=round(mean_n, 2),
            blur_laplacian=round(mean_lap, 2),
            estimated_crowd_density=crowd_density,
            recommended_profile="E7",
            reasoning=(
                f"Elevated sensor noise/compression artifacts detected (noise={mean_n:.2f}). "
                "Recommend E7 with bilateral denoising and mixed-augmentation detector robustness."
            ),
        )

    if crowd_density == "high":
        return EnvironmentDiagnosis(
            condition="crowded",
            mean_brightness=round(mean_b, 2),
            contrast_std=round(mean_c, 2),
            noise_score=round(mean_n, 2),
            blur_laplacian=round(mean_lap, 2),
            estimated_crowd_density=crowd_density,
            recommended_profile="E6",
            reasoning=(
                "High pedestrian density and frequent partial occlusions detected. "
                "Recommend E6 (resizing + normalization + occlusion-augmented detector profile) "
                "for the best balance of IDF1 and real-time FPS."
            ),
        )

    return EnvironmentDiagnosis(
        condition="normal",
        mean_brightness=round(mean_b, 2),
        contrast_std=round(mean_c, 2),
        noise_score=round(mean_n, 2),
        blur_laplacian=round(mean_lap, 2),
        estimated_crowd_density=crowd_density,
        recommended_profile="E6",
        reasoning=(
            f"Balanced lighting ({mean_b:.1f}/255) and clean signal (noise={mean_n:.2f}). "
            "Recommend E6 for high MOTA/IDF1 with strong processing FPS."
        ),
    )
