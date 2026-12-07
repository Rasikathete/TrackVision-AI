"""DeepSORT Multi-Object Tracker with Kalman Filter + Appearance Embeddings + Occlusion Handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ai_engine.config import TrackingConfig
from ai_engine.detection import Detection


PALETTE_BGR: List[Tuple[int, int, int]] = [
    (235, 206, 135),  # sky cyan
    (99, 185, 52),    # emerald
    (60, 146, 251),   # amber-orange
    (246, 130, 59),   # cobalt
    (153, 72, 236),   # pink-magenta
    (212, 182, 6),    # teal
    (113, 113, 248),  # coral
    (247, 85, 168),   # purple
    (36, 191, 251),   # gold
    (168, 229, 74),   # lime
]


def color_for_id(track_id: int) -> Tuple[int, int, int]:
    return PALETTE_BGR[(track_id - 1) % len(PALETTE_BGR)]


def hex_for_id(track_id: int) -> str:
    b, g, r = color_for_id(track_id)
    return f"#{r:02x}{g:02x}{b:02x}"


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between (N, 4) and (M, 4) [x1, y1, x2, y2]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = np.split(boxes_a, 4, axis=1)
    bx1, by1, bx2, by2 = np.split(boxes_b, 4, axis=1)

    inter_x1 = np.maximum(ax1, bx1.T)
    inter_y1 = np.maximum(ay1, by1.T)
    inter_x2 = np.minimum(ax2, bx2.T)
    inter_y2 = np.minimum(ay2, by2.T)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(1.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b.T - inter_area
    return (inter_area / np.maximum(union, 1e-6)).astype(np.float32)


def extract_appearance_feature(frame_bgr: np.ndarray, bbox: List[float]) -> np.ndarray:
    """Extract L2-normalized spatial-color HSV + edge histogram appearance descriptor (DeepSORT Re-ID)."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(bbox[0])))
    y1 = max(0, min(h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(w, int(bbox[2])))
    y2 = max(y1 + 1, min(h, int(bbox[3])))

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return np.ones(48, dtype=np.float32) / np.sqrt(48.0)

    crop_resized = cv2.resize(crop, (32, 64), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2HSV)

    # Split upper torso and lower body for discriminative clothing appearance
    upper = hsv[:32, :, :]
    lower = hsv[32:, :, :]

    hist_u = cv2.calcHist([upper], [0, 1], None, [12, 2], [0, 180, 0, 256]).flatten()
    hist_l = cv2.calcHist([lower], [0, 1], None, [12, 2], [0, 180, 0, 256]).flatten()
    feat = np.concatenate([hist_u, hist_l]).astype(np.float32)
    norm = np.linalg.norm(feat)
    if norm > 1e-6:
        feat /= norm
    else:
        feat = np.ones_like(feat) / np.sqrt(len(feat))
    return feat


class KalmanBoxTracker:
    """Constant-velocity Kalman Filter tracking [cx, cy, area, aspect, vx, vy, va]."""

    def __init__(self, bbox: List[float], track_id: int, appearance: np.ndarray) -> None:
        self.track_id = track_id
        self.kf = cv2.KalmanFilter(7, 4)
        self.kf.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.kf.measurementMatrix = np.eye(4, 7, dtype=np.float32)
        self.kf.processNoiseCov = np.eye(7, dtype=np.float32) * 0.03
        self.kf.processNoiseCov[4:, 4:] *= 0.2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.4
        self.kf.errorCovPost = np.eye(7, dtype=np.float32) * 5.0

        z = self._bbox_to_z(bbox)
        self.kf.statePost = np.array(
            [[z[0]], [z[1]], [z[2]], [z[3]], [0.0], [0.0], [0.0]],
            dtype=np.float32,
        )

        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.confidence = 0.8
        self.appearance_gallery: List[np.ndarray] = [appearance]
        self.mean_appearance: np.ndarray = appearance.copy()
        self.trajectory: List[Tuple[float, float]] = [(float(z[0]), float(z[1]))]

    @staticmethod
    def _bbox_to_z(bbox: List[float]) -> np.ndarray:
        w = max(2.0, bbox[2] - bbox[0])
        h = max(2.0, bbox[3] - bbox[1])
        cx = bbox[0] + w * 0.5
        cy = bbox[1] + h * 0.5
        area = w * h
        aspect = w / h
        return np.array([cx, cy, area, aspect], dtype=np.float32)

    @staticmethod
    def _x_to_bbox(x: np.ndarray) -> List[float]:
        cx, cy, area, aspect = float(x[0]), float(x[1]), max(16.0, float(x[2])), max(0.2, float(x[3]))
        w = np.sqrt(area * aspect)
        h = area / max(w, 1.0)
        return [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5]

    def predict(self) -> List[float]:
        if self.kf.statePost[2, 0] + self.kf.statePost[6, 0] <= 0:
            self.kf.statePost[6, 0] = 0.0
        pred = self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self._x_to_bbox(pred.flatten()[:4])

    def update(self, bbox: List[float], appearance: np.ndarray, confidence: float) -> None:
        self.time_since_update = 0
        self.hits += 1
        self.confidence = confidence
        z = self._bbox_to_z(bbox).reshape(4, 1)
        self.kf.correct(z)

        self.appearance_gallery.append(appearance)
        if len(self.appearance_gallery) > 25:
            self.appearance_gallery.pop(0)
        mean_feat = np.mean(self.appearance_gallery, axis=0)
        norm = np.linalg.norm(mean_feat)
        self.mean_appearance = mean_feat / norm if norm > 1e-6 else mean_feat

        cx = (bbox[0] + bbox[2]) * 0.5
        cy = (bbox[1] + bbox[3]) * 0.5
        self.trajectory.append((float(cx), float(cy)))
        if len(self.trajectory) > 40:
            self.trajectory.pop(0)

    def current_bbox(self) -> List[float]:
        return self._x_to_bbox(self.kf.statePost.flatten()[:4])


@dataclass
class TrackState:
    track_id: int
    bbox: List[float]
    confidence: float
    status: str  # "Tracking" | "Occluded"
    time_since_update: int
    color_hex: str
    trajectory: List[List[float]] = field(default_factory=list)


class DeepSORTTracker:
    """DeepSORT-style tracker combining Kalman motion prediction, HSV appearance cosine cost, and IoU matching."""

    def __init__(self, config: Optional[TrackingConfig] = None) -> None:
        self.config = config or TrackingConfig()
        self.tracks: List[KalmanBoxTracker] = []
        self._next_id = 1
        self.total_unique_ids = 0

    def update(self, detections: List[Detection], frame_bgr: np.ndarray) -> List[TrackState]:
        # 1. Predict all existing tracks forward
        predicted_boxes: List[List[float]] = []
        for trk in self.tracks:
            predicted_boxes.append(trk.predict())

        det_boxes = np.array([d.bbox for d in detections], dtype=np.float32) if detections else np.zeros((0, 4), dtype=np.float32)
        det_features = [extract_appearance_feature(frame_bgr, d.bbox) for d in detections]

        matched_pairs: List[Tuple[int, int]] = []
        unmatched_tracks = list(range(len(self.tracks)))
        unmatched_dets = list(range(len(detections)))

        if len(self.tracks) > 0 and len(detections) > 0:
            trk_boxes = np.array(predicted_boxes, dtype=np.float32)
            ious = iou_matrix(trk_boxes, det_boxes)

            # Cosine distance matrix between track appearance and detection appearance
            trk_feats = np.stack([t.mean_appearance for t in self.tracks], axis=0)
            det_feat_mat = np.stack(det_features, axis=0)
            cosine_sim = np.clip(trk_feats @ det_feat_mat.T, -1.0, 1.0)
            cosine_dist = 1.0 - cosine_sim

            # Combined DeepSORT association cost (gating impossible spatial jumps)
            w_app = float(self.config.appearance_weight)
            iou_dist = 1.0 - ious
            cost_matrix = w_app * cosine_dist + (1.0 - w_app) * iou_dist

            # Gate out pairs with zero spatial overlap AND excessive center distance
            h_img, w_img = frame_bgr.shape[:2]
            diag = np.hypot(w_img, h_img)
            for ti, tb in enumerate(trk_boxes):
                tcx, tcy = (tb[0] + tb[2]) * 0.5, (tb[1] + tb[3]) * 0.5
                for di, db in enumerate(det_boxes):
                    dcx, dcy = (db[0] + db[2]) * 0.5, (db[1] + db[3]) * 0.5
                    norm_dist = np.hypot(tcx - dcx, tcy - dcy) / max(diag, 1.0)
                    if ious[ti, di] < (1.0 - self.config.max_iou_distance) and norm_dist > 0.14:
                        cost_matrix[ti, di] = 1e6
                    elif cosine_dist[ti, di] > self.config.max_cosine_distance and ious[ti, di] < 0.25:
                        cost_matrix[ti, di] = 1e6

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_t = set()
            matched_d = set()
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 0.85:
                    matched_pairs.append((int(r), int(c)))
                    matched_t.add(int(r))
                    matched_d.add(int(c))

            unmatched_tracks = [i for i in range(len(self.tracks)) if i not in matched_t]
            unmatched_dets = [i for i in range(len(detections)) if i not in matched_d]

        # 2. Update matched tracks
        for ti, di in matched_pairs:
            self.tracks[ti].update(
                detections[di].bbox,
                det_features[di],
                detections[di].confidence,
            )

        # 3. Create new tracks for unmatched detections
        for di in unmatched_dets:
            trk = KalmanBoxTracker(
                detections[di].bbox,
                self._next_id,
                det_features[di],
            )
            trk.confidence = detections[di].confidence
            self.tracks.append(trk)
            self._next_id += 1
            self.total_unique_ids += 1

        # 4. Prune expired tracks and emit active/occluded TrackStates
        alive_tracks: List[KalmanBoxTracker] = []
        outputs: List[TrackState] = []
        for trk in self.tracks:
            if trk.time_since_update <= self.config.max_age:
                alive_tracks.append(trk)
                # Only emit confirmed tracks that are actively tracked or briefly occluded (<= 6 frames)
                if trk.hits >= self.config.n_init and trk.time_since_update <= 6:
                    status = "Tracking" if trk.time_since_update == 0 else "Occluded"
                    outputs.append(
                        TrackState(
                            track_id=trk.track_id,
                            bbox=[round(v, 2) for v in trk.current_bbox()],
                            confidence=round(float(trk.confidence), 3),
                            status=status,
                            time_since_update=trk.time_since_update,
                            color_hex=hex_for_id(trk.track_id),
                            trajectory=[[round(p[0], 1), round(p[1], 1)] for p in trk.trajectory],
                        )
                    )
        self.tracks = alive_tracks
        return outputs
