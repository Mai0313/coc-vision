"""Score detections against labelled boxes: average precision per class and a count of what was found, missed and made up."""

from __future__ import annotations

from typing import Any
from dataclasses import field, dataclass

import numpy as np
import torch
from torchvision.ops import box_iou


@dataclass
class Frame:
    """One image's labelled boxes and detections, in the image's pixels.

    A labelled box with a negative label is one no detection is charged for: a detection on it is neither right nor false, and it is never missed.
    """

    id: str
    size: tuple[int, int]
    gt_boxes: torch.Tensor
    gt_labels: torch.Tensor
    boxes: torch.Tensor
    labels: torch.Tensor
    scores: torch.Tensor
    path: str = ""
    screen: str = ""
    gt_styles: list[str] = field(default_factory=list)
    scope: str = ""
    # Filled by `score_frames` at the score threshold: per detection `right`, `wrong`, `false`, `edge`, `ignored` or `below`, per labelled box `right`, `wrong`, `missed` or `ignored`, and per labelled box the detection that found it (-1 for none).
    pred_status: list[str] = field(default_factory=list)
    gt_status: list[str] = field(default_factory=list)
    gt_match: list[int] = field(default_factory=list)


def average_precision(scores: list[float], hits: list[bool], positives: int) -> float:
    """Return the area under the precision-recall curve with precision made monotone (all points).

    Args:
        scores: Each detection's score.
        hits: Whether each detection found a labelled box.
        positives: Number of labelled boxes.

    Returns:
        The average precision, 0 when there are no labelled boxes.
    """
    if positives == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores, np.float64), kind="stable")
    tp = np.cumsum(np.asarray(hits, np.float64)[order]) if hits else np.zeros(0)
    fp = np.cumsum(1 - np.asarray(hits, np.float64)[order]) if hits else np.zeros(0)
    recall = np.concatenate(([0.0], tp / positives, [1.0]))
    precision = np.concatenate(([1.0], tp / np.maximum(tp + fp, 1e-9), [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def _touches_edge(box: torch.Tensor, width: int, margin: float) -> bool:
    return bool(box[0] <= margin or box[2] >= width - margin)


def _greedy(
    iou: torch.Tensor, order: list[int], allowed: torch.Tensor, threshold: float
) -> dict[int, int]:
    """Match detections, strongest first, each to the free allowed box it overlaps most."""
    taken = torch.zeros(iou.shape[1], dtype=torch.bool)
    matches = {}
    for i in order:
        candidates = iou[i].masked_fill(~allowed[i] | taken, -1)
        if candidates.numel() and candidates.max() >= threshold:
            j = int(candidates.argmax())
            taken[j] = True
            matches[i] = j
    return matches


def _outcomes(
    f: Frame, iou: torch.Tensor, strong: list[int], iou_threshold: float, edge_margin: float
) -> None:
    """Record the outcome of each strong detection and each labelled box on the frame."""
    valid = f.gt_labels >= 0
    hit_ignored = (iou >= iou_threshold) & ~valid.unsqueeze(0)
    found = _greedy(iou, strong, valid.unsqueeze(0).expand(len(f.boxes), -1), iou_threshold)
    f.pred_status = ["below"] * len(f.boxes)
    f.gt_status = ["missed" if v else "ignored" for v in valid.tolist()]
    f.gt_match = [-1] * len(f.gt_boxes)
    for i in strong:
        if i in found:
            j = found[i]
            status = "right" if int(f.labels[i]) == int(f.gt_labels[j]) else "wrong"
            f.gt_status[j] = status
            f.gt_match[j] = i
        elif hit_ignored[i].any():
            status = "ignored"
        elif _touches_edge(f.boxes[i], f.size[0], edge_margin):
            status = "edge"
        else:
            status = "false"
        f.pred_status[i] = status


def score_frames(
    frames: list[Frame],
    iou_threshold: float = 0.5,
    score_threshold: float = 0.3,
    edge_margin: float = 8.0,
) -> dict[str, Any]:
    """Score detections against labelled boxes and record each one's outcome on its frame.

    Average precision uses every detection, matched within its class. The counts use the detections scoring at least `score_threshold`, matched to boxes of any class, so a box found under the wrong class counts as `wrong` rather than both missed and false. An unmatched detection reaching within `edge_margin` pixels of the left or right edge is `edge`, not `false`: the labels leave out cards the screen cuts off.

    Args:
        frames: The frames; their `pred_status`, `gt_status` and `gt_match` are filled in.
        iou_threshold: Least overlap for a detection to find a box.
        score_threshold: Least score of a detection the counts use.
        edge_margin: Distance in pixels from the left or right edge within which an unmatched detection is `edge`.

    Returns:
        `map50` (mean over the classes with labelled boxes), the average precision per class, and the counts: `boxes`, `right`, `wrong`, `missed`, `false` and `edge`.
    """
    scores: dict[int, list[float]] = {}
    hits: dict[int, list[bool]] = {}
    positives: dict[int, int] = {}
    counts = dict.fromkeys(("boxes", "right", "wrong", "missed", "false", "edge"), 0)
    for f in frames:
        valid = f.gt_labels >= 0
        for c in f.gt_labels[valid].tolist():
            positives[c] = positives.get(c, 0) + 1
        iou = (
            box_iou(f.boxes.float(), f.gt_boxes.float())
            if len(f.boxes) and len(f.gt_boxes)
            else torch.zeros(len(f.boxes), len(f.gt_boxes))
        )
        order = torch.argsort(f.scores, descending=True, stable=True).tolist()
        hit_ignored = (iou >= iou_threshold) & ~valid.unsqueeze(0)

        same_class = (f.labels.unsqueeze(1) == f.gt_labels.unsqueeze(0)) & valid.unsqueeze(0)
        matched = _greedy(iou, order, same_class, iou_threshold)
        for i in order:
            if i not in matched and (
                hit_ignored[i].any() or _touches_edge(f.boxes[i], f.size[0], edge_margin)
            ):
                continue
            c = int(f.labels[i])
            scores.setdefault(c, []).append(float(f.scores[i]))
            hits.setdefault(c, []).append(i in matched)

        strong = [i for i in order if f.scores[i] >= score_threshold]
        _outcomes(f, iou, strong, iou_threshold, edge_margin)
        counts["boxes"] += int(valid.sum())
        for key in ("right", "wrong", "missed"):
            counts[key] += f.gt_status.count(key)
        for key in ("false", "edge"):
            counts[key] += f.pred_status.count(key)

    ap = {
        c: average_precision(scores.get(c, []), hits.get(c, []), n) for c, n in positives.items()
    }
    return {"map50": float(np.mean(list(ap.values()))) if ap else 0.0, "ap50": ap, **counts}
