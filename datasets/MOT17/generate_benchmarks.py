"""Generate realistic multi-scene CCTV benchmark videos and MOT17-format ground truth.

Creates 4 surveillance sequences inside datasets/MOT17/:
  - MOT17-Mall-01 (Shopping Mall, 12 pedestrians, pillar occlusion)
  - MOT17-Airport-02 (Airport Concourse, 15 pedestrians, crowded crossings)
  - MOT17-Campus-03 (University Campus, 10 pedestrians, scale & walking paths)
  - MOT17-Factory-04 (Manufacturing Facility, 8 pedestrians, low-light & sensor noise)

Each sequence produces:
  - video.mp4 (H.264/mp4v, 960x540, 20 FPS, 120 frames = 6.0s)
  - gt/gt.txt (MOT17 CSV: frame,id,left,top,width,height,1,1,visibility)
  - seqinfo.ini
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class SimPerson:
    pid: int
    x: float
    y: float
    vx: float
    vy: float
    w: float
    h: float
    shirt_color: Tuple[int, int, int]
    pants_color: Tuple[int, int, int]
    phase: float


SCENES = [
    {
        "seq_id": "MOT17-Mall-01",
        "title": "Shopping Mall Atrium Cam 01",
        "location": "Shopping Mall",
        "n_people": 12,
        "frames": 110,
        "fps": 20,
        "width": 960,
        "height": 540,
        "darkness": 1.0,
        "noise_std": 2.0,
        "pillar": (450, 140, 515, 500),
        "bg_tint": (132, 138, 146),
        "seed": 101,
    },
    {
        "seq_id": "MOT17-Airport-02",
        "title": "Airport Terminal Concourse B",
        "location": "Airport",
        "n_people": 15,
        "frames": 110,
        "fps": 20,
        "width": 960,
        "height": 540,
        "darkness": 0.96,
        "noise_std": 2.5,
        "pillar": (320, 120, 380, 490),
        "bg_tint": (140, 134, 126),
        "seed": 202,
    },
    {
        "seq_id": "MOT17-Campus-03",
        "title": "University Campus Walkway North",
        "location": "University Campus",
        "n_people": 10,
        "frames": 100,
        "fps": 20,
        "width": 960,
        "height": 540,
        "darkness": 1.0,
        "noise_std": 1.5,
        "pillar": None,
        "bg_tint": (126, 142, 128),
        "seed": 303,
    },
    {
        "seq_id": "MOT17-Factory-04",
        "title": "Manufacturing Bay Low-Light Cam 04",
        "location": "Manufacturing Facility",
        "n_people": 8,
        "frames": 100,
        "fps": 20,
        "width": 960,
        "height": 540,
        "darkness": 0.55,  # genuinely low-light
        "noise_std": 5.5,  # realistic low-light sensor noise
        "pillar": (540, 150, 605, 510),
        "bg_tint": (48, 52, 58),
        "seed": 404,
    },
]

OUTFIT_COLORS = [
    ((220, 140, 40), (60, 55, 50)),
    ((70, 180, 90), (45, 45, 70)),
    ((60, 90, 225), (50, 50, 55)),
    ((200, 95, 195), (40, 60, 80)),
    ((50, 195, 220), (65, 55, 45)),
    ((210, 210, 215), (50, 50, 65)),
    ((185, 120, 240), (45, 55, 55)),
    ((95, 225, 180), (60, 45, 45)),
]


def _draw_background(w: int, h: int, tint: Tuple[int, int, int], location: str) -> np.ndarray:
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    # Upper wall gradient
    for y in range(h):
        alpha = y / float(h)
        if y < int(h * 0.34):
            col = [int(tint[c] * (0.75 + 0.3 * alpha)) for c in range(3)]
        else:
            # Floor perspective brightness
            col = [int(tint[c] * (1.1 + 0.45 * alpha)) for c in range(3)]
        bg[y, :] = col

    # Subtle floor tiles / lanes
    horizon = int(h * 0.34)
    cv2.line(bg, (0, horizon), (w, horizon), (80, 85, 95), 2)
    for gx in range(-200, w + 200, 120):
        cv2.line(bg, (w // 2 + (gx - w // 2) // 3, horizon), (gx, h), (70, 74, 84), 1)
    for gy in range(horizon + 35, h, 48):
        cv2.line(bg, (0, gy), (w, gy), (66, 70, 80), 1)

    cv2.putText(
        bg,
        f"CCTV // {location.upper()}",
        (w - 280, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (135, 145, 165),
        1,
        cv2.LINE_AA,
    )
    return bg


def _draw_person(canvas: np.ndarray, p: SimPerson, frame_idx: int) -> None:
    x, y, bw, bh = int(round(p.x)), int(round(p.y)), int(round(p.w)), int(round(p.h))
    cx = x + bw // 2
    stride = int(round(np.sin(frame_idx * 0.35 + p.phase) * max(3, bw * 0.14)))

    # Ground shadow
    cv2.ellipse(canvas, (cx, y + bh), (int(bw * 0.42), max(4, bh // 16)), 0, 0, 360, (20, 22, 26), -1)

    # Legs (walking gait)
    hip_y = y + int(bh * 0.56)
    foot_y = y + bh - 2
    cv2.line(canvas, (cx - bw // 6, hip_y), (cx - bw // 6 + stride, foot_y), p.pants_color, max(4, bw // 5))
    cv2.line(canvas, (cx + bw // 6, hip_y), (cx + bw // 6 - stride, foot_y), p.pants_color, max(4, bw // 5))

    # Torso
    torso_top = y + int(bh * 0.22)
    cv2.rectangle(
        canvas,
        (x + int(bw * 0.16), torso_top),
        (x + int(bw * 0.84), hip_y + 2),
        p.shirt_color,
        -1,
    )
    # Arms
    cv2.line(canvas, (x + int(bw * 0.16), torso_top + 4), (x + 2, hip_y - stride // 2), p.shirt_color, max(3, bw // 7))
    cv2.line(canvas, (x + int(bw * 0.84), torso_top + 4), (x + bw - 2, hip_y + stride // 2), p.shirt_color, max(3, bw // 7))

    # Head
    head_r = max(5, int(bw * 0.24))
    cv2.circle(canvas, (cx, y + head_r + 2), head_r, (190, 165, 145), -1)


def generate_all_benchmarks(base_dir: str | Path) -> List[dict]:
    """Generate all benchmark sequences and return metadata records."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    generated: List[dict] = []

    for sc in SCENES:
        seq_dir = base / sc["seq_id"]
        gt_dir = seq_dir / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        video_path = seq_dir / "video.mp4"
        gt_path = gt_dir / "gt.txt"

        rng = np.random.default_rng(sc["seed"])
        w, h = sc["width"], sc["height"]
        bg_template = _draw_background(w, h, sc["bg_tint"], sc["location"])

        people: List[SimPerson] = []
        for idx in range(1, sc["n_people"] + 1):
            ph = float(rng.integers(76, 118))
            pw = ph * 0.42
            px = float(rng.integers(30, w - int(pw) - 30))
            py = float(rng.integers(int(h * 0.34), h - int(ph) - 18))
            vx = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 4.2))
            vy = float(rng.uniform(-1.1, 1.1))
            shirt, pants = OUTFIT_COLORS[(idx - 1) % len(OUTFIT_COLORS)]
            people.append(SimPerson(idx, px, py, vx, vy, pw, ph, shirt, pants, float(idx)))

        writer = None
        for codec in ("avc1", "mp4v"):
            wr = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*codec), sc["fps"], (w, h))
            if wr.isOpened():
                writer = wr
                break
        if writer is None:
            raise RuntimeError(f"Could not open VideoWriter for {video_path}")

        gt_lines: List[str] = []
        pillar = sc["pillar"]

        for f_idx in range(1, sc["frames"] + 1):
            frame = bg_template.copy()
            # Sort by y+h for proper depth ordering
            people.sort(key=lambda p: p.y + p.h)

            for p in people:
                p.x += p.vx
                p.y += p.vy
                if p.x <= 12 or p.x + p.w >= w - 12:
                    p.vx *= -1.0
                    p.x = max(12.0, min(w - p.w - 12.0, p.x))
                if p.y <= h * 0.30 or p.y + p.h >= h - 10:
                    p.vy *= -1.0
                    p.y = max(h * 0.30, min(h - p.h - 10.0, p.y))

                _draw_person(frame, p, f_idx)

                vis = 1.0
                if pillar is not None:
                    px1, py1, px2, py2 = pillar
                    ox1 = max(p.x, px1)
                    ox2 = min(p.x + p.w, px2)
                    if ox2 > ox1:
                        overlap = (ox2 - ox1) / p.w
                        vis = max(0.0, 1.0 - overlap)

                gt_lines.append(
                    f"{f_idx},{p.pid},{p.x:.2f},{p.y:.2f},{p.w:.2f},{p.h:.2f},1,1,{vis:.2f}"
                )

            # Foreground occluding architectural pillar
            if pillar is not None:
                px1, py1, px2, py2 = pillar
                cv2.rectangle(frame, (px1, py1), (px2, py2), (55, 60, 70), -1)
                cv2.rectangle(frame, (px1, py1), (px2, py2), (82, 88, 100), 2)

            # Apply scene lighting & sensor noise
            if sc["darkness"] != 1.0:
                frame = np.clip(frame.astype(np.float32) * sc["darkness"], 0, 255).astype(np.uint8)
            if sc["noise_std"] > 0:
                noise = rng.normal(0.0, sc["noise_std"], frame.shape).astype(np.float32)
                frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

            writer.write(frame)

        writer.release()
        gt_path.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

        seqinfo = (
            "[Sequence]\n"
            f"name={sc['seq_id']}\n"
            f"frameRate={sc['fps']}\n"
            f"seqLength={sc['frames']}\n"
            f"imWidth={w}\n"
            f"imHeight={h}\n"
        )
        (seq_dir / "seqinfo.ini").write_text(seqinfo, encoding="utf-8")

        generated.append(
            {
                "seq_id": sc["seq_id"],
                "title": sc["title"],
                "location": sc["location"],
                "video_path": str(video_path),
                "gt_path": str(gt_path),
                "fps": sc["fps"],
                "frames": sc["frames"],
                "resolution": f"{w}x{h}",
                "people_count": sc["n_people"],
            }
        )
    return generated


if __name__ == "__main__":
    out = Path(__file__).resolve().parent
    records = generate_all_benchmarks(out)
    for rec in records:
        print(f"Generated {rec['seq_id']}: {rec['resolution']} @ {rec['fps']}fps, {rec['people_count']} people")
