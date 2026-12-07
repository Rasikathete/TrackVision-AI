"""FastAPI API Routes for TrackVision AI."""

from __future__ import annotations

import base64
import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ai_engine.augmentation import apply_training_augmentation
from ai_engine.config import AugmentationConfig, PreprocessingConfig
from ai_engine.pipeline import probe_video_metadata
from ai_engine.preprocessing import preprocess_frame
from backend.database.models import ExperimentRun, ProcessingJob, User, VideoAsset, get_db
from backend.services.auth_service import create_access_token, get_current_user, verify_password
from backend.services.job_service import (
    REPORTS_DIR,
    UPLOADS_DIR,
    build_profile_from_request,
    launch_tracking_job_async,
    save_experiment_suite_to_db,
)
from backend.services.report_service import generate_csv_report, generate_pdf_report
from experiments.comparison import compute_recommendation, run_experiment_suite
from experiments.configs.profiles import get_abcd_mapping, get_research_profiles

router = APIRouter(prefix="/api")


# ---------- Pydantic Schemas ----------
class LoginRequest(BaseModel):
    username: str
    password: str


class StartJobRequest(BaseModel):
    video_id: int
    video_name: Optional[str] = None
    camera_location: Optional[str] = None
    profile_code: str = "E6"
    preprocessing: Optional[Dict[str, Any]] = None
    augmentation: Optional[Dict[str, Any]] = None
    tracking: Optional[Dict[str, Any]] = None


class PreviewTransformRequest(BaseModel):
    video_id: Optional[int] = None
    frame_index: int = 12
    preprocessing: Dict[str, Any]
    augmentation: Dict[str, Any]


class RunExperimentsRequest(BaseModel):
    profiles: Optional[List[str]] = None
    seeds: List[int] = [42, 108]
    max_frames: int = 50


# ---------- Auth ----------
@router.post("/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == payload.username).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_access_token(user)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "username": user.username,
            "full_name": user.full_name,
            "role": user.role,
        },
    }


@router.get("/auth/me")
def me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "username": current_user.username,
        "full_name": current_user.full_name,
        "role": current_user.role,
    }


# ---------- Dashboard Overview ----------
@router.get("/dashboard/summary")
def dashboard_summary(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    jobs = db.query(ProcessingJob).order_by(ProcessingJob.created_at.desc()).all()
    completed = [j for j in jobs if j.status == "completed"]

    total_videos = len(completed)
    total_people = sum(j.unique_people_tracked for j in completed)
    avg_mota = round(sum(j.mota for j in completed) / len(completed), 2) if completed else 0.0
    avg_idf1 = round(sum(j.idf1 for j in completed) / len(completed), 2) if completed else 0.0
    current_fps = round(completed[0].processing_fps, 2) if completed else 0.0
    total_idsw = sum(j.identity_switches for j in completed)
    detected_people = sum(j.peak_concurrent_people for j in completed)

    recent_activity = []
    for j in jobs[:10]:
        v = j.video
        recent_activity.append(
            {
                "job_id": j.id,
                "video_id": j.video_id,
                "video_name": v.name if v else f"Video #{j.video_id}",
                "camera_location": v.camera_location if v else "Unknown",
                "environment_condition": v.environment_condition if v else "normal",
                "profile_code": j.profile_code,
                "status": j.status,
                "progress_pct": j.progress_pct,
                "unique_people_tracked": j.unique_people_tracked,
                "identity_switches": j.identity_switches,
                "mota": j.mota,
                "idf1": j.idf1,
                "processing_fps": j.processing_fps,
                "created_at": j.created_at.isoformat() if j.created_at else None,
            }
        )

    return {
        "kpis": {
            "total_videos_processed": total_videos,
            "total_unique_people_tracked": total_people,
            "average_tracking_accuracy": avg_mota,
            "average_idf1": avg_idf1,
            "current_fps": current_fps,
            "number_of_identity_switches": total_idsw,
            "number_of_detected_people": detected_people,
        },
        "recent_activity": recent_activity,
    }


# ---------- Videos & Upload ----------
@router.get("/videos")
def list_videos(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    assets = db.query(VideoAsset).order_by(VideoAsset.id.asc()).all()
    return [
        {
            "id": a.id,
            "name": a.name,
            "camera_location": a.camera_location,
            "source_type": a.source_type,
            "resolution": a.resolution,
            "width": a.width,
            "height": a.height,
            "fps": a.fps,
            "duration_sec": a.duration_sec,
            "frame_count": a.frame_count,
            "environment_condition": a.environment_condition,
            "environment_details": a.environment_details,
            "has_ground_truth": bool(a.gt_path),
            "created_at": a.created_at.isoformat() if a.created_at else None,
        }
        for a in assets
    ]


@router.post("/videos/upload")
async def upload_video(
    file: UploadFile = File(...),
    name: str = Form(...),
    camera_location: str = Form("Shopping Mall"),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".mp4", ".avi", ".mov", ".mkv"):
        raise HTTPException(status_code=400, detail="Only MP4 or AVI video files are supported.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex[:10]}{ext}"
    dest = UPLOADS_DIR / safe_name
    with dest.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        meta = probe_video_metadata(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid video file: {exc}") from exc

    asset = VideoAsset(
        name=name.strip() or (file.filename or "Uploaded CCTV Clip"),
        camera_location=camera_location,
        source_type="upload",
        file_path=str(dest),
        gt_path=None,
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
    db.refresh(asset)

    return {
        "id": asset.id,
        "name": asset.name,
        "camera_location": asset.camera_location,
        "source_type": asset.source_type,
        "resolution": asset.resolution,
        "width": asset.width,
        "height": asset.height,
        "fps": asset.fps,
        "duration_sec": asset.duration_sec,
        "frame_count": asset.frame_count,
        "environment_condition": asset.environment_condition,
        "environment_details": asset.environment_details,
    }


# ---------- Processing Jobs & Live Tracking ----------
@router.get("/jobs")
def list_jobs(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    jobs = db.query(ProcessingJob).order_by(ProcessingJob.id.desc()).all()
    return [_serialize_job(j) for j in jobs]


@router.post("/jobs/start")
def start_job(payload: StartJobRequest, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    asset = db.query(VideoAsset).filter(VideoAsset.id == payload.video_id).first()
    if asset is None:
        raise HTTPException(status_code=404, detail="Video asset not found")

    if payload.video_name:
        asset.name = payload.video_name.strip()
    if payload.camera_location:
        asset.camera_location = payload.camera_location
    db.commit()

    profile = build_profile_from_request(
        payload.profile_code,
        prep_overrides=payload.preprocessing,
        aug_overrides=payload.augmentation,
        trk_overrides=payload.tracking,
    )

    job = ProcessingJob(
        video_id=asset.id,
        profile_code=profile.code,
        status="queued",
        progress_pct=0.0,
        preprocessing_config=profile.preprocessing.to_dict(),
        augmentation_config=profile.augmentation.to_dict(),
        tracking_config=profile.tracking.to_dict(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    launch_tracking_job_async(job.id, profile)
    return _serialize_job(job)


@router.get("/jobs/{job_id}")
def get_job(job_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _serialize_job(job)


@router.get("/jobs/{job_id}/telemetry")
def get_job_telemetry(job_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.telemetry_path or not Path(job.telemetry_path).exists():
        raise HTTPException(status_code=404, detail="Telemetry not ready yet")
    data = json.loads(Path(job.telemetry_path).read_text(encoding="utf-8"))
    return {
        "job": _serialize_job(job),
        "summary": data.get("summary", {}),
        "frames": data.get("frames", []),
    }


@router.get("/jobs/{job_id}/frame/{frame_idx}")
def get_job_frame_image(job_id: int, frame_idx: int, db: Session = Depends(get_db)):
    """Stream a single JPEG frame from the processed video (or source video) for crisp canvas overlay playback."""
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    if job is None or job.video is None:
        raise HTTPException(status_code=404, detail="Job not found")

    src_path = Path(job.video.file_path)
    if not src_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found")

    cap = cv2.VideoCapture(str(src_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx - 1))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=404, detail="Frame out of range")

    prep = PreprocessingConfig(**(job.preprocessing_config or {}))
    proc, _ = preprocess_frame(frame, prep)
    ok_enc, buf = cv2.imencode(".jpg", proc, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok_enc:
        raise HTTPException(status_code=500, detail="JPEG encoding failed")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


# ---------- Preprocessing & Augmentation Preview (Screen 4) ----------
@router.get("/profiles")
def list_profiles(_: User = Depends(get_current_user)):
    profiles = get_research_profiles()
    return {
        "profiles": [p.to_dict() for p in profiles.values()],
        "abcd_mapping": get_abcd_mapping(),
    }


def _b64_jpeg(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@router.post("/preprocessing/preview")
def preview_preprocessing_and_augmentation(
    payload: PreviewTransformRequest,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    asset = (
        db.query(VideoAsset).filter(VideoAsset.id == payload.video_id).first()
        if payload.video_id
        else db.query(VideoAsset).order_by(VideoAsset.id.asc()).first()
    )
    if asset is None or not Path(asset.file_path).exists():
        raise HTTPException(status_code=404, detail="No video available for preview")

    cap = cv2.VideoCapture(asset.file_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 30)
    f_idx = max(1, min(total, int(payload.frame_index)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx - 1)
    ok, raw_frame = cap.read()
    cap.release()
    if not ok or raw_frame is None:
        raise HTTPException(status_code=400, detail="Failed to read video frame")

    prep_cfg = PreprocessingConfig(**{k: v for k, v in payload.preprocessing.items() if k in PreprocessingConfig.__dataclass_fields__})
    aug_cfg = AugmentationConfig(**{k: v for k, v in payload.augmentation.items() if k in AugmentationConfig.__dataclass_fields__})

    prep_frame, _ = preprocess_frame(raw_frame, prep_cfg)

    # Sample bounding boxes from GT if available, otherwise illustrative center boxes
    sample_boxes = []
    if asset.gt_path and Path(asset.gt_path).exists():
        for line in Path(asset.gt_path).read_text(encoding="utf-8").splitlines():
            parts = line.split(",")
            if len(parts) >= 6 and int(float(parts[0])) == f_idx:
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                sample_boxes.append([x, y, x + w, y + h])
    if not sample_boxes:
        fh, fw = raw_frame.shape[:2]
        sample_boxes = [[fw * 0.25, fh * 0.35, fw * 0.34, fh * 0.72], [fw * 0.58, fh * 0.38, fw * 0.67, fh * 0.75]]

    aug_frame, aug_boxes, _, aug_meta = apply_training_augmentation(
        raw_frame, sample_boxes, [1] * len(sample_boxes), aug_cfg
    )
    # Draw transformed training annotations on the augmented training preview
    aug_annotated = aug_frame.copy()
    for b in aug_boxes:
        cv2.rectangle(aug_annotated, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (34, 211, 238), 2)

    orig_annotated = raw_frame.copy()
    for b in sample_boxes:
        cv2.rectangle(orig_annotated, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (52, 211, 153), 2)

    return {
        "frame_index": f_idx,
        "video_name": asset.name,
        "original_image": _b64_jpeg(orig_annotated),
        "preprocessed_image": _b64_jpeg(prep_frame),
        "augmented_training_image": _b64_jpeg(aug_annotated),
        "augmentation_meta": aug_meta,
    }


# ---------- Experiments & Performance Comparison (Screen 5) ----------
@router.get("/experiments/latest")
def get_latest_experiments(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    latest_row = db.query(ExperimentRun).order_by(ExperimentRun.id.desc()).first()
    if latest_row is None:
        return {"experiments": [], "recommendation": compute_recommendation([])}

    rows = (
        db.query(ExperimentRun)
        .filter(ExperimentRun.suite_id == latest_row.suite_id)
        .order_by(ExperimentRun.id.asc())
        .all()
    )
    experiments = [
        {
            "id": r.id,
            "suite_id": r.suite_id,
            "code": r.code,
            "name": r.name,
            "preprocessing_label": r.preprocessing_label,
            "augmentation_label": r.augmentation_label,
            "mota_mean": r.mota_mean,
            "mota_std": r.mota_std,
            "idf1_mean": r.idf1_mean,
            "idf1_std": r.idf1_std,
            "id_switches_mean": r.id_switches_mean,
            "fps_mean": r.fps_mean,
            "precision_mean": r.precision_mean,
            "recall_mean": r.recall_mean,
            "is_recommended": r.is_recommended,
            "details": r.details,
        }
        for r in rows
    ]
    recommendation = compute_recommendation(experiments)
    return {
        "suite_id": latest_row.suite_id,
        "experiments": experiments,
        "recommendation": recommendation,
        "abcd_mapping": get_abcd_mapping(),
    }


@router.post("/experiments/run")
def trigger_experiments(
    payload: RunExperimentsRequest,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    result = run_experiment_suite(
        profile_codes=payload.profiles,
        seeds=payload.seeds,
        max_frames=payload.max_frames,
        save_results=True,
    )
    suite_id = save_experiment_suite_to_db(db, result)
    result["suite_id"] = suite_id
    result["abcd_mapping"] = get_abcd_mapping()
    return result


# ---------- Reports & Exports (Screen 6) ----------
@router.get("/reports/summary")
def report_summary(
    job_id: Optional[int] = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    job = (
        db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if job_id
        else db.query(ProcessingJob).filter(ProcessingJob.status == "completed").order_by(ProcessingJob.id.desc()).first()
    )
    exp_payload = get_latest_experiments(db, _)
    return {
        "job": _serialize_job(job) if job else None,
        "experiments": exp_payload["experiments"],
        "recommendation": exp_payload["recommendation"],
    }


@router.get("/reports/export/pdf")
def export_pdf(
    job_id: Optional[int] = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    summary = report_summary(job_id=job_id, db=db, _=_)
    out_pdf = REPORTS_DIR / f"TrackVision_Report_{uuid.uuid4().hex[:6]}.pdf"
    generate_pdf_report(
        out_pdf_path=out_pdf,
        job_data=summary["job"],
        experiments=summary["experiments"],
        recommendation=summary["recommendation"],
    )
    return FileResponse(
        path=str(out_pdf),
        media_type="application/pdf",
        filename="TrackVision_AI_Analytics_Report.pdf",
    )


@router.get("/reports/export/csv")
def export_csv(
    job_id: Optional[int] = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    summary = report_summary(job_id=job_id, db=db, _=_)
    csv_text = generate_csv_report(summary["job"], summary["experiments"])
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="TrackVision_AI_Analytics_Report.csv"'},
    )


def _serialize_job(j: ProcessingJob) -> dict:
    v = j.video
    return {
        "id": j.id,
        "video_id": j.video_id,
        "video_name": v.name if v else f"Video #{j.video_id}",
        "camera_location": v.camera_location if v else "Unknown",
        "resolution": v.resolution if v else "N/A",
        "source_fps": v.fps if v else 0.0,
        "duration_sec": v.duration_sec if v else 0.0,
        "frame_count": v.frame_count if v else 0,
        "environment_condition": v.environment_condition if v else "normal",
        "environment_details": v.environment_details if v else {},
        "profile_code": j.profile_code,
        "status": j.status,
        "progress_pct": j.progress_pct,
        "error_message": j.error_message,
        "processed_video_url": j.processed_video_url,
        "preprocessing_config": j.preprocessing_config,
        "augmentation_config": j.augmentation_config,
        "tracking_config": j.tracking_config,
        "unique_people_tracked": j.unique_people_tracked,
        "peak_concurrent_people": j.peak_concurrent_people,
        "avg_detected_people": j.avg_detected_people,
        "identity_switches": j.identity_switches,
        "processing_fps": j.processing_fps,
        "mota": j.mota,
        "idf1": j.idf1,
        "motp": j.motp,
        "precision": j.precision,
        "recall": j.recall,
        "summary_json": j.summary_json,
        "created_at": j.created_at.isoformat() if j.created_at else None,
        "completed_at": j.completed_at.isoformat() if j.completed_at else None,
    }
