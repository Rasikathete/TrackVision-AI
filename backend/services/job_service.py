"""Video processing job manager, dataset initialization, and experiment persistence."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from ai_engine.config import AugmentationConfig, ExperimentProfile, PreprocessingConfig, TrackingConfig
from ai_engine.pipeline import probe_video_metadata, run_tracking_pipeline
from backend.database.models import ExperimentRun, ProcessingJob, SessionLocal, VideoAsset
from datasets.MOT17.generate_benchmarks import SCENES, generate_all_benchmarks
from experiments.comparison import compute_recommendation, run_experiment_suite
from experiments.configs.profiles import get_research_profiles


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets" / "MOT17"
OUTPUT_DIR = PROJECT_ROOT / "output"
PROCESSED_VIDEOS_DIR = OUTPUT_DIR / "processed_videos"
REPORTS_DIR = OUTPUT_DIR / "reports"
UPLOADS_DIR = OUTPUT_DIR / "uploads"

_JOB_LOCK = threading.Lock()


def ensure_sample_datasets_and_seed() -> None:
    """Generate benchmark MOT17 sequences if missing and register them in the database."""
    missing = [sc["seq_id"] for sc in SCENES if not (DATASETS_DIR / sc["seq_id"] / "video.mp4").exists()]
    if missing:
        generate_all_benchmarks(DATASETS_DIR)

    db = SessionLocal()
    try:
        for sc in SCENES:
            seq_dir = DATASETS_DIR / sc["seq_id"]
            vid_path = seq_dir / "video.mp4"
            gt_path = seq_dir / "gt" / "gt.txt"
            existing = db.query(VideoAsset).filter(VideoAsset.file_path == str(vid_path)).first()
            if existing is None and vid_path.exists():
                meta = probe_video_metadata(vid_path)
                asset = VideoAsset(
                    name=sc["title"],
                    camera_location=sc["location"],
                    source_type="dataset",
                    file_path=str(vid_path),
                    gt_path=str(gt_path) if gt_path.exists() else None,
                    resolution=meta["resolution"],
                    width=meta["width"],
                    height=meta["height"],
                    fps=meta["fps"],
                    duration_sec=meta["duration_sec"],
                    frame_count=meta["frame_count"],
                    environment_condition=meta["environment"]["condition"],
                    environment_details=meta["environment"],
                )
                db.add(asset)
        db.commit()

        # Seed initial completed tracking job for immediate demo inspection if none exists
        seed_job_id = None
        seed_profile = None
        if db.query(ProcessingJob).count() == 0:
            first_asset = db.query(VideoAsset).order_by(VideoAsset.id.asc()).first()
            if first_asset is not None:
                profiles = get_research_profiles()
                seed_profile = profiles["E6"]
                job = ProcessingJob(
                    video_id=first_asset.id,
                    profile_code="E6",
                    status="queued",
                    progress_pct=0.0,
                    preprocessing_config=seed_profile.preprocessing.to_dict(),
                    augmentation_config=seed_profile.augmentation.to_dict(),
                    tracking_config=seed_profile.tracking.to_dict(),
                )
                db.add(job)
                db.commit()
                db.refresh(job)
                seed_job_id = job.id

        # Seed initial experiment suite if DB has no ExperimentRun rows
        if db.query(ExperimentRun).count() == 0:
            results_file = PROJECT_ROOT / "experiments" / "results" / "latest_comparison.json"
            if results_file.exists():
                payload = json.loads(results_file.read_text(encoding="utf-8"))
            else:
                payload = run_experiment_suite(max_frames=45, seeds=[42, 108], save_results=True)
            save_experiment_suite_to_db(db, payload)
    finally:
        db.close()

    if seed_job_id is not None and seed_profile is not None:
        _execute_tracking_job_sync(seed_job_id, seed_profile)


def save_experiment_suite_to_db(db, payload: dict) -> str:
    suite_id = f"suite-{uuid.uuid4().hex[:8]}"
    rec_code = payload.get("recommendation", {}).get("recommended_code", "E6")
    for exp in payload.get("experiments", []):
        row = ExperimentRun(
            suite_id=suite_id,
            code=exp["code"],
            name=exp["name"],
            preprocessing_label=exp.get("preprocessing_label", ""),
            augmentation_label=exp.get("augmentation_label", ""),
            mota_mean=exp["mota_mean"],
            mota_std=exp.get("mota_std", 0.0),
            idf1_mean=exp["idf1_mean"],
            idf1_std=exp.get("idf1_std", 0.0),
            id_switches_mean=exp["id_switches_mean"],
            fps_mean=exp["fps_mean"],
            precision_mean=exp.get("precision_mean", 0.0),
            recall_mean=exp.get("recall_mean", 0.0),
            details=exp,
            is_recommended=(exp["code"] == rec_code),
        )
        db.add(row)
    db.commit()
    return suite_id


def build_profile_from_request(
    profile_code: str,
    prep_overrides: Optional[dict] = None,
    aug_overrides: Optional[dict] = None,
    trk_overrides: Optional[dict] = None,
) -> ExperimentProfile:
    profiles = get_research_profiles()
    base = profiles.get(profile_code, profiles["E6"])
    prep_dict = base.preprocessing.to_dict()
    aug_dict = base.augmentation.to_dict()
    trk_dict = base.tracking.to_dict()

    if prep_overrides:
        prep_dict.update({k: v for k, v in prep_overrides.items() if k in prep_dict})
    if aug_overrides:
        aug_dict.update({k: v for k, v in aug_overrides.items() if k in aug_dict})
    if trk_overrides:
        trk_dict.update({k: v for k, v in trk_overrides.items() if k in trk_dict})

    return ExperimentProfile(
        code=profile_code,
        name=base.name if not prep_overrides and not aug_overrides else f"Custom ({profile_code})",
        description=base.description,
        preprocessing=PreprocessingConfig(**prep_dict),
        augmentation=AugmentationConfig(**aug_dict),
        tracking=TrackingConfig(**trk_dict),
    )


def _execute_tracking_job_sync(job_id: int, profile: ExperimentProfile) -> None:
    db = SessionLocal()
    try:
        job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if job is None:
            return
        asset = db.query(VideoAsset).filter(VideoAsset.id == job.video_id).first()
        if asset is None:
            job.status = "failed"
            job.error_message = "Source video asset missing"
            db.commit()
            return

        job.status = "processing"
        job.progress_pct = 5.0
        db.commit()

        out_video_name = f"job_{job_id}_{profile.code}.mp4"
        out_video_path = PROCESSED_VIDEOS_DIR / out_video_name
        telemetry_path = PROCESSED_VIDEOS_DIR / f"job_{job_id}_telemetry.json"

        def on_progress(done: int, total: int) -> None:
            pct = min(98.0, round((done / float(max(1, total))) * 95.0 + 3.0, 1))
            if done % 15 == 0 or done == total:
                job.progress_pct = pct
                db.commit()

        result = run_tracking_pipeline(
            video_path=asset.file_path,
            output_video_path=out_video_path,
            telemetry_json_path=telemetry_path,
            profile=profile,
            gt_txt_path=asset.gt_path,
            progress_cb=on_progress,
        )
        summary = result["summary"]

        job.status = "completed"
        job.progress_pct = 100.0
        job.processed_video_url = f"/output/processed_videos/{out_video_name}"
        job.telemetry_path = str(telemetry_path)
        job.unique_people_tracked = summary["unique_people_tracked"]
        job.peak_concurrent_people = summary["peak_concurrent_people"]
        job.avg_detected_people = summary["avg_detected_people"]
        job.identity_switches = summary["identity_switches"]
        job.processing_fps = summary["processing_fps"]
        job.mota = summary["mota"]
        job.idf1 = summary["idf1"]
        job.motp = summary["motp"]
        job.precision = summary["precision"]
        job.recall = summary["recall"]
        job.summary_json = summary
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as exc:
        db.rollback()
        j = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if j:
            j.status = "failed"
            j.error_message = str(exc)
            db.commit()
    finally:
        db.close()


def launch_tracking_job_async(job_id: int, profile: ExperimentProfile) -> None:
    t = threading.Thread(target=_execute_tracking_job_sync, args=(job_id, profile), daemon=True)
    t.start()
