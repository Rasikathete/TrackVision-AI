"""Research Experimentation Engine (E1..E7) & Decision-Support Recommendation Engine.

Runs multi-seed experiments across MOT17 / benchmark sequences, measures MOTA, IDF1,
Identity Switches (IDSW), and FPS, saves structured JSON results in experiments/results/,
and computes data-driven recommendations balancing accuracy and throughput.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.config import ExperimentProfile
from ai_engine.pipeline import run_tracking_pipeline
from experiments.configs.profiles import get_research_profiles


def discover_sequences(datasets_dir: Optional[Path] = None) -> List[dict]:
    """Discover available MOT17-structured sequences containing video.mp4 and gt/gt.txt."""
    base = datasets_dir or (PROJECT_ROOT / "datasets" / "MOT17")
    sequences: List[dict] = []
    if not base.exists():
        return sequences

    for seq_dir in sorted(base.iterdir()):
        if not seq_dir.is_dir():
            continue
        vid = seq_dir / "video.mp4"
        gt = seq_dir / "gt" / "gt.txt"
        if vid.exists() and gt.exists():
            sequences.append(
                {
                    "seq_id": seq_dir.name,
                    "video_path": vid,
                    "gt_path": gt,
                }
            )
    return sequences


def compute_recommendation(aggregated_rows: List[dict], scene_condition: str = "all") -> dict:
    """Decision-support engine selecting optimal accuracy/FPS tradeoff from measured metrics."""
    if not aggregated_rows:
        return {
            "recommended_code": "E6",
            "best_mota_code": "E7",
            "best_idf1_code": "E7",
            "fastest_code": "E2",
            "summary": "Run experiments to generate data-driven recommendations.",
        }

    best_mota = max(aggregated_rows, key=lambda r: r["mota_mean"])
    best_idf1 = max(aggregated_rows, key=lambda r: r["idf1_mean"])
    fastest = max(aggregated_rows, key=lambda r: r["fps_mean"])
    lowest_idsw = min(aggregated_rows, key=lambda r: r["id_switches_mean"])

    # Balanced score normalizing IDF1, MOTA, IDSW, and FPS
    max_fps = max(r["fps_mean"] for r in aggregated_rows) or 1.0
    max_idsw = max(r["id_switches_mean"] for r in aggregated_rows) or 1.0

    best_balanced = None
    best_score = -1e9
    for row in aggregated_rows:
        idf1_n = row["idf1_mean"] / 100.0
        mota_n = max(0.0, row["mota_mean"]) / 100.0
        fps_n = row["fps_mean"] / max_fps
        idsw_penalty = row["id_switches_mean"] / max_idsw
        if scene_condition in ("low_light", "noisy"):
            score = 0.45 * mota_n + 0.35 * idf1_n + 0.10 * fps_n - 0.10 * idsw_penalty
        else:
            score = 0.35 * idf1_n + 0.30 * mota_n + 0.25 * fps_n - 0.10 * idsw_penalty
        if score > best_score:
            best_score = score
            best_balanced = row

    rec = best_balanced or best_idf1
    summary = (
        f"Configuration {rec['code']} ({rec['name']}) provides the best overall balance of "
        f"IDF1 ({rec['idf1_mean']:.1f}%), MOTA ({rec['mota_mean']:.1f}%), "
        f"identity consistency ({rec['id_switches_mean']:.1f} avg switches), and throughput ({rec['fps_mean']:.1f} FPS). "
        f"For maximum accuracy regardless of compute cost, {best_mota['code']} leads MOTA at {best_mota['mota_mean']:.1f}%."
    )

    return {
        "recommended_code": rec["code"],
        "recommended_name": rec["name"],
        "best_mota_code": best_mota["code"],
        "best_idf1_code": best_idf1["code"],
        "lowest_idsw_code": lowest_idsw["code"],
        "fastest_code": fastest["code"],
        "summary": summary,
    }


def run_experiment_suite(
    profile_codes: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    max_frames: int = 60,
    seq_filter: Optional[List[str]] = None,
    save_results: bool = True,
) -> dict:
    """Execute E1..E7 across benchmark sequences and multiple random seeds."""
    profiles_map = get_research_profiles()
    selected_codes = profile_codes or list(profiles_map.keys())
    seed_list = seeds or [42, 108]
    sequences = discover_sequences()
    if seq_filter:
        sequences = [s for s in sequences if s["seq_id"] in seq_filter]

    if not sequences:
        raise RuntimeError("No MOT17 benchmark sequences found in datasets/MOT17")

    raw_runs: List[dict] = []
    aggregated: List[dict] = []

    for code in selected_codes:
        base_profile: ExperimentProfile = profiles_map[code]
        seed_metrics = []
        per_sequence_breakdown = []

        for seed in seed_list:
            # Clone profile with seed for deterministic augmentation/tracker reproducibility
            profile = ExperimentProfile(
                code=base_profile.code,
                name=base_profile.name,
                description=base_profile.description,
                preprocessing=base_profile.preprocessing,
                augmentation=base_profile.augmentation,
                tracking=base_profile.tracking,
            )
            profile.augmentation.seed = seed

            for seq in sequences:
                res = run_tracking_pipeline(
                    video_path=seq["video_path"],
                    output_video_path=None,
                    telemetry_json_path=None,
                    profile=profile,
                    gt_txt_path=seq["gt_path"],
                    max_frames=max_frames,
                )
                s = res["summary"]
                run_record = {
                    "code": code,
                    "seed": seed,
                    "seq_id": seq["seq_id"],
                    "environment": s["environment"]["condition"],
                    "mota": s["mota"],
                    "idf1": s["idf1"],
                    "motp": s["motp"],
                    "precision": s["precision"],
                    "recall": s["recall"],
                    "id_switches": s["identity_switches"],
                    "fps": s["processing_fps"],
                    "unique_people_tracked": s["unique_people_tracked"],
                }
                raw_runs.append(run_record)
                seed_metrics.append(run_record)
                if seed == seed_list[0]:
                    per_sequence_breakdown.append(run_record)

        aggregated.append(
            {
                "code": code,
                "name": base_profile.name,
                "description": base_profile.description,
                "preprocessing_label": (
                    "None"
                    if not base_profile.preprocessing.normalization and base_profile.preprocessing.resize_preset == "native"
                    else ("Advanced (CLAHE + Denoise + Norm)" if base_profile.preprocessing.clahe_contrast else "Resize + Normalization")
                ),
                "augmentation_label": _describe_aug(base_profile),
                "mota_mean": round(float(np.mean([r["mota"] for r in seed_metrics])), 2),
                "mota_std": round(float(np.std([r["mota"] for r in seed_metrics])), 2),
                "idf1_mean": round(float(np.mean([r["idf1"] for r in seed_metrics])), 2),
                "idf1_std": round(float(np.std([r["idf1"] for r in seed_metrics])), 2),
                "id_switches_mean": round(float(np.mean([r["id_switches"] for r in seed_metrics])), 2),
                "fps_mean": round(float(np.mean([r["fps"] for r in seed_metrics])), 2),
                "precision_mean": round(float(np.mean([r["precision"] for r in seed_metrics])), 2),
                "recall_mean": round(float(np.mean([r["recall"] for r in seed_metrics])), 2),
                "seeds": seed_list,
                "sequences": per_sequence_breakdown,
            }
        )

    recommendation = compute_recommendation(aggregated)
    payload = {
        "experiments": aggregated,
        "raw_runs": raw_runs,
        "recommendation": recommendation,
        "sequences_evaluated": [s["seq_id"] for s in sequences],
        "seeds": seed_list,
    }

    if save_results:
        out_dir = PROJECT_ROOT / "experiments" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "latest_comparison.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    return payload


def _describe_aug(p: ExperimentProfile) -> str:
    aug = p.augmentation
    parts = []
    if aug.horizontal_flip or aug.scaling:
        parts.append("Geometric")
    if aug.brightness_variation != "none" or abs(aug.contrast_adjustable - 1.0) > 1e-2:
        parts.append("Photometric")
    if aug.occlusion_simulation:
        parts.append("Occlusion")
    return "None" if not parts else " + ".join(parts)


if __name__ == "__main__":
    result = run_experiment_suite(max_frames=45, seeds=[42, 108])
    print("=== TrackVision AI Experiment Comparison ===")
    for row in result["experiments"]:
        print(
            f"{row['code']:3s} | MOTA: {row['mota_mean']:6.2f}% | "
            f"IDF1: {row['idf1_mean']:6.2f}% | IDSW: {row['id_switches_mean']:5.1f} | "
            f"FPS: {row['fps_mean']:5.1f} | {row['name']}"
        )
    print("\nRecommendation:", result["recommendation"]["summary"])
