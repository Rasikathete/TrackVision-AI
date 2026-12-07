"""Automated test suite for TrackVision AI (AI Engine + FastAPI Backend)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.augmentation import apply_training_augmentation
from ai_engine.config import AugmentationConfig, PreprocessingConfig
from ai_engine.evaluation import evaluate_mot_sequence
from ai_engine.preprocessing import analyze_video_environment, preprocess_frame
from backend.main import app, lifespan


def test_preprocessing_deterministic_and_environment_detection():
    dark_frames = [np.full((360, 640, 3), 25, dtype=np.uint8) for _ in range(4)]
    diag = analyze_video_environment(dark_frames)
    assert diag.condition == "low_light"
    assert diag.recommended_profile == "E7"

    cfg = PreprocessingConfig(
        resize_preset="640x360",
        normalization=True,
        noise_reduction=True,
        clahe_contrast=True,
    )
    out, scale_xy = preprocess_frame(dark_frames[0], cfg)
    assert out.shape == (360, 640, 3)
    assert scale_xy == (1.0, 1.0)


def test_training_augmentation_preserves_boxes():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    boxes = [[100.0, 80.0, 180.0, 260.0]]
    cfg = AugmentationConfig(
        horizontal_flip=True,
        horizontal_flip_prob=1.0,
        occlusion_simulation=True,
        seed=42,
    )
    aug_img, aug_boxes, cats, meta = apply_training_augmentation(img, boxes, [1], cfg)
    assert aug_img.shape == (360, 640, 3)
    assert len(aug_boxes) == 1
    assert len(cats) == 1
    assert "applied" in meta


def test_mot_evaluator_exact_metrics():
    gt = {
        1: [(1, [10, 10, 50, 100]), (2, [100, 10, 140, 100])],
        2: [(1, [14, 10, 54, 100]), (2, [104, 10, 144, 100])],
    }
    pred = {
        1: [(10, [10, 10, 50, 100]), (20, [100, 10, 140, 100])],
        2: [(10, [14, 10, 54, 100]), (20, [104, 10, 144, 100])],
    }
    metrics = evaluate_mot_sequence(gt, pred, iou_threshold=0.5, fps=25.0)
    assert metrics.mota == 100.0
    assert metrics.idf1 == 100.0
    assert metrics.id_switches == 0


def test_api_end_to_end_workflow():
    async def _run():
        async with lifespan(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Health
                h = await client.get("/health")
                assert h.status_code == 200
                assert h.json()["status"] == "ok"

                # 2. Login
                login = await client.post(
                    "/api/auth/login",
                    json={"username": "admin", "password": "trackvision2026"},
                )
                assert login.status_code == 200
                token = login.json()["access_token"]
                headers = {"Authorization": f"Bearer {token}"}

                # 3. Dashboard summary
                dash = await client.get("/api/dashboard/summary", headers=headers)
                assert dash.status_code == 200
                assert dash.json()["kpis"]["total_videos_processed"] >= 1

                # 4. Videos list
                vids = await client.get("/api/videos", headers=headers)
                assert vids.status_code == 200
                assert len(vids.json()) >= 4

                # 5. Preprocessing preview
                prev = await client.post(
                    "/api/preprocessing/preview",
                    headers=headers,
                    json={
                        "video_id": vids.json()[0]["id"],
                        "frame_index": 10,
                        "preprocessing": {"resize_preset": "640x360", "normalization": True},
                        "augmentation": {"horizontal_flip": True, "occlusion_simulation": True},
                    },
                )
                assert prev.status_code == 200
                assert prev.json()["preprocessed_image"].startswith("data:image/jpeg;base64,")

                # 6. Experiments comparison
                exps = await client.get("/api/experiments/latest", headers=headers)
                assert exps.status_code == 200
                assert len(exps.json()["experiments"]) == 7

                # 6b. Jobs telemetry & frame endpoint
                jobs = await client.get("/api/jobs", headers=headers)
                assert jobs.status_code == 200
                done_jobs = [j for j in jobs.json() if j["status"] == "completed"]
                assert len(done_jobs) >= 1
                jid = done_jobs[0]["id"]

                tel = await client.get(f"/api/jobs/{jid}/telemetry", headers=headers)
                assert tel.status_code == 200
                assert len(tel.json()["frames"]) > 10

                frm = await client.get(f"/api/jobs/{jid}/frame/1")
                assert frm.status_code == 200
                assert frm.headers["content-type"] == "image/jpeg"

                # 7. PDF & CSV report export
                pdf_res = await client.get("/api/reports/export/pdf", headers=headers)
                assert pdf_res.status_code == 200
                assert pdf_res.headers["content-type"] == "application/pdf"
                assert len(pdf_res.content) > 1000

                csv_res = await client.get("/api/reports/export/csv", headers=headers)
                assert csv_res.status_code == 200
                assert "MOTA_Mean" in csv_res.text

    asyncio.run(_run())
