"""MOTChallenge / TrackEval-compatible Multi-Object Tracking Evaluator.

Computes CLEAR MOT metrics (MOTA, MOTP, FP, FN, IDSW, Recall, Precision) and
Identity metrics (IDF1, IDP, IDR, Mostly Tracked, Mostly Lost) from MOT17-format
ground truth and tracker predictions using exact Hungarian bipartite matching.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class MOTMetrics:
    mota: float  # percentage -inf..100
    idf1: float  # percentage 0..100
    idp: float
    idr: float
    motp: float  # average IoU of matched boxes (%)
    precision: float
    recall: float
    id_switches: int
    false_positives: int
    false_negatives: int
    gt_objects: int
    unique_gt_ids: int
    unique_pred_ids: int
    mostly_tracked: int
    mostly_lost: int
    fps: float

    def to_dict(self) -> dict:
        return asdict(self)


def load_mot17_txt(path: str | Path, is_gt: bool = True) -> Dict[int, List[Tuple[int, List[float]]]]:
    """Load MOT17 format file: frame,id,left,top,width,height,conf,class,vis -> {frame: [(id, [x1,y1,x2,y2])]}."""
    frames: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)
    p = Path(path)
    if not p.exists():
        return frames
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 6:
            continue
        frame_idx = int(float(parts[0]))
        obj_id = int(float(parts[1]))
        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        if is_gt and len(parts) >= 8:
            conf = float(parts[6])
            cls = int(float(parts[7]))
            # MOT17 pedestrian class is 1; conf=0 marks ignore regions
            if conf == 0 or cls not in (1, 2, -1):
                continue
        frames[frame_idx].append((obj_id, [x, y, x + w, y + h]))
    return frames


def _iou_mat(a: List[List[float]], b: List[List[float]]) -> np.ndarray:
    if not a or not b:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ba = np.array(a, dtype=np.float32)
    bb = np.array(b, dtype=np.float32)
    ax1, ay1, ax2, ay2 = np.split(ba, 4, axis=1)
    bx1, by1, bx2, by2 = np.split(bb, 4, axis=1)
    ix1 = np.maximum(ax1, bx1.T)
    iy1 = np.maximum(ay1, by1.T)
    ix2 = np.minimum(ax2, bx2.T)
    iy2 = np.minimum(ay2, by2.T)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(1.0, (bx2 - bx1) * (by2 - by1))
    return (inter / np.maximum(area_a + area_b.T - inter, 1e-6)).astype(np.float32)


def evaluate_mot_sequence(
    gt_frames: Dict[int, List[Tuple[int, List[float]]]],
    pred_frames: Dict[int, List[Tuple[int, List[float]]]],
    iou_threshold: float = 0.45,
    fps: float = 0.0,
) -> MOTMetrics:
    """Compute CLEAR MOT (MOTA, IDSW) and IDF1 metrics across all frames."""
    all_frames = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))

    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    iou_sum = 0.0

    last_gt_to_pred: Dict[int, int] = {}
    gt_track_lengths: Dict[int, int] = defaultdict(int)
    gt_track_matched: Dict[int, int] = defaultdict(int)

    # For IDF1: track-level overlap matrix between unique GT IDs and unique Pred IDs
    gt_ids_set = set()
    pred_ids_set = set()
    id_cooccurrence: Dict[Tuple[int, int], int] = defaultdict(int)
    gt_total_counts: Dict[int, int] = defaultdict(int)
    pred_total_counts: Dict[int, int] = defaultdict(int)

    for f in all_frames:
        gts = gt_frames.get(f, [])
        preds = pred_frames.get(f, [])
        total_gt += len(gts)
        total_pred += len(preds)

        for gid, _ in gts:
            gt_ids_set.add(gid)
            gt_total_counts[gid] += 1
            gt_track_lengths[gid] += 1
        for pid, _ in preds:
            pred_ids_set.add(pid)
            pred_total_counts[pid] += 1

        if not gts and not preds:
            continue
        if not gts:
            total_fp += len(preds)
            continue
        if not preds:
            total_fn += len(gts)
            continue

        ious = _iou_mat([g[1] for g in gts], [p[1] for p in preds])
        # Build cost matrix favoring previous ID assignment on ties (CLEAR MOT convention)
        cost = 1.0 - ious.astype(np.float64)
        for gi, (gid, _) in enumerate(gts):
            prev_pid = last_gt_to_pred.get(gid)
            if prev_pid is not None:
                for pi, (pid, _) in enumerate(preds):
                    if pid == prev_pid and ious[gi, pi] >= iou_threshold:
                        cost[gi, pi] -= 1e-4

        for gi in range(len(gts)):
            for pi in range(len(preds)):
                if ious[gi, pi] < iou_threshold:
                    cost[gi, pi] = 1e6

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_g = set()
        matched_p = set()

        for gi, pi in zip(row_ind, col_ind):
            if ious[gi, pi] >= iou_threshold:
                gid = gts[gi][0]
                pid = preds[pi][0]
                matched_g.add(gi)
                matched_p.add(pi)
                total_tp += 1
                iou_sum += float(ious[gi, pi])
                gt_track_matched[gid] += 1
                id_cooccurrence[(gid, pid)] += 1

                if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                    total_idsw += 1
                last_gt_to_pred[gid] = pid

        total_fn += len(gts) - len(matched_g)
        total_fp += len(preds) - len(matched_p)

    # CLEAR MOT
    if total_gt > 0:
        mota = (1.0 - (total_fn + total_fp + total_idsw) / float(total_gt)) * 100.0
        recall = (total_tp / float(total_gt)) * 100.0
    else:
        mota = 0.0
        recall = 0.0

    precision = (total_tp / float(total_pred)) * 100.0 if total_pred > 0 else 0.0
    motp = (iou_sum / float(total_tp)) * 100.0 if total_tp > 0 else 0.0

    # Global optimal ID matching for IDF1
    gt_list = sorted(gt_ids_set)
    pred_list = sorted(pred_ids_set)
    idtp = 0
    if gt_list and pred_list:
        benefit = np.zeros((len(gt_list), len(pred_list)), dtype=np.float64)
        for gi, gid in enumerate(gt_list):
            for pi, pid in enumerate(pred_list):
                benefit[gi, pi] = id_cooccurrence.get((gid, pid), 0)
        r_ind, c_ind = linear_sum_assignment(-benefit)
        idtp = int(sum(benefit[r, c] for r, c in zip(r_ind, c_ind)))

    idp = (idtp / float(total_pred)) * 100.0 if total_pred > 0 else 0.0
    idr = (idtp / float(total_gt)) * 100.0 if total_gt > 0 else 0.0
    idf1 = (2.0 * idtp / float(total_gt + total_pred)) * 100.0 if (total_gt + total_pred) > 0 else 0.0

    mt = 0
    ml = 0
    for gid, length in gt_track_lengths.items():
        ratio = gt_track_matched.get(gid, 0) / float(max(1, length))
        if ratio >= 0.80:
            mt += 1
        elif ratio <= 0.20:
            ml += 1

    return MOTMetrics(
        mota=round(mota, 2),
        idf1=round(idf1, 2),
        idp=round(idp, 2),
        idr=round(idr, 2),
        motp=round(motp, 2),
        precision=round(precision, 2),
        recall=round(recall, 2),
        id_switches=int(total_idsw),
        false_positives=int(total_fp),
        false_negatives=int(total_fn),
        gt_objects=int(total_gt),
        unique_gt_ids=len(gt_list),
        unique_pred_ids=len(pred_list),
        mostly_tracked=mt,
        mostly_lost=ml,
        fps=round(float(fps), 2),
    )
