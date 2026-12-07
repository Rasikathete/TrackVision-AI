"""Canonical Research Experiment Profiles (E1..E7) & Quick Configurations (A..D)."""

from __future__ import annotations

from typing import Dict

from ai_engine.config import (
    AugmentationConfig,
    ExperimentProfile,
    PreprocessingConfig,
    TrackingConfig,
)


def get_research_profiles() -> Dict[str, ExperimentProfile]:
    """Return the 7 structured research experiment profiles defined in Part 6."""
    return {
        "E1": ExperimentProfile(
            code="E1",
            name="Baseline (Original Images)",
            description="No preprocessing and no training augmentation. Raw baseline.",
            preprocessing=PreprocessingConfig(
                resize_preset="native",
                normalization=False,
                noise_reduction=False,
                clahe_contrast=False,
                contrast_factor=1.0,
                brightness_delta=0.0,
                gamma=1.0,
            ),
            augmentation=AugmentationConfig(
                horizontal_flip=False,
                scaling=False,
                brightness_variation="none",
                contrast_adjustable=1.0,
                occlusion_simulation=False,
            ),
            tracking=TrackingConfig(confidence_threshold=0.40, max_age=12),
        ),
        "E2": ExperimentProfile(
            code="E2",
            name="Preprocessing Only (Resize + Norm)",
            description="Standard 640x360 resizing and dynamic-range normalization.",
            preprocessing=PreprocessingConfig(
                resize_preset="640x360",
                normalization=True,
                noise_reduction=False,
                clahe_contrast=False,
            ),
            augmentation=AugmentationConfig(),
            tracking=TrackingConfig(confidence_threshold=0.38, max_age=15),
        ),
        "E3": ExperimentProfile(
            code="E3",
            name="Geometric Augmentation Only",
            description="Horizontal flip and random scaling applied to training split only.",
            preprocessing=PreprocessingConfig(
                resize_preset="native",
                normalization=False,
            ),
            augmentation=AugmentationConfig(
                horizontal_flip=True,
                scaling=True,
            ),
            tracking=TrackingConfig(confidence_threshold=0.36, max_age=16),
        ),
        "E4": ExperimentProfile(
            code="E4",
            name="Photometric Augmentation Only",
            description="Brightness and contrast variations during training for lighting invariance.",
            preprocessing=PreprocessingConfig(
                resize_preset="native",
                normalization=False,
            ),
            augmentation=AugmentationConfig(
                brightness_variation="medium",
                contrast_adjustable=1.25,
            ),
            tracking=TrackingConfig(confidence_threshold=0.36, max_age=16),
        ),
        "E5": ExperimentProfile(
            code="E5",
            name="Occlusion Simulation Only",
            description="CoarseDropout / Cutout occlusion simulation during training.",
            preprocessing=PreprocessingConfig(
                resize_preset="native",
                normalization=False,
            ),
            augmentation=AugmentationConfig(
                occlusion_simulation=True,
                occlusion_prob=0.5,
                occlusion_max_holes=3,
            ),
            tracking=TrackingConfig(confidence_threshold=0.35, max_age=22),
        ),
        "E6": ExperimentProfile(
            code="E6",
            name="Basic Preprocessing + Mixed Augmentation",
            description="Resizing + normalization paired with geometric, photometric & occlusion augmentation.",
            preprocessing=PreprocessingConfig(
                resize_preset="640x360",
                normalization=True,
                noise_reduction=False,
                clahe_contrast=False,
            ),
            augmentation=AugmentationConfig(
                horizontal_flip=True,
                scaling=True,
                brightness_variation="medium",
                contrast_adjustable=1.2,
                occlusion_simulation=True,
                occlusion_prob=0.45,
            ),
            tracking=TrackingConfig(confidence_threshold=0.33, max_age=24),
        ),
        "E7": ExperimentProfile(
            code="E7",
            name="Adaptive Advanced Prep + Mixed Aug",
            description="Resizing, normalization, bilateral noise reduction & CLAHE + full mixed augmentation.",
            preprocessing=PreprocessingConfig(
                resize_preset="640x360",
                normalization=True,
                noise_reduction=True,
                noise_method="bilateral",
                clahe_contrast=True,
                contrast_factor=1.12,
                gamma=0.88,
            ),
            augmentation=AugmentationConfig(
                horizontal_flip=True,
                scaling=True,
                brightness_variation="high",
                contrast_adjustable=1.35,
                occlusion_simulation=True,
                occlusion_prob=0.55,
                occlusion_max_holes=4,
            ),
            tracking=TrackingConfig(confidence_threshold=0.31, max_age=26),
        ),
    }


def get_abcd_mapping() -> Dict[str, str]:
    """Maps Screen 5 A/B/C/D comparison mode to canonical E1/E2/E3-E5/E6-E7 profiles."""
    return {
        "A": "E1",  # Original images
        "B": "E2",  # Preprocessing only
        "C": "E5",  # Augmentation only (occlusion/mixed)
        "D": "E7",  # Preprocessing + Augmentation
    }
