import torch
import pytest

from coc_vision.models.components.box_metrics import Frame, score_frames, average_precision

A, B, C = 0, 1, 2


def _frame(
    gt: list[tuple[list[float], int]], preds: list[tuple[list[float], int, float]]
) -> Frame:
    return Frame(
        id="f",
        size=(1600, 900),
        gt_boxes=torch.tensor([b for b, _ in gt], dtype=torch.float32).reshape(-1, 4),
        gt_labels=torch.tensor([c for _, c in gt], dtype=torch.long),
        boxes=torch.tensor([b for b, _, _ in preds], dtype=torch.float32).reshape(-1, 4),
        labels=torch.tensor([c for _, c, _ in preds], dtype=torch.long),
        scores=torch.tensor([s for _, _, s in preds], dtype=torch.float32),
    )


def _card(centre: float) -> list[float]:
    return [centre - 54, 743, centre + 54, 888]


def test_counts_tell_right_wrong_missed_false_and_edge() -> None:
    """Each detection and each labelled card gets one outcome, and the counts add them up."""
    frame = _frame(
        gt=[(_card(200), A), (_card(321), B), (_card(442), C), (_card(563), -1)],
        preds=[
            (_card(202), A, 0.9),  # right
            (_card(320), C, 0.8),  # found under the wrong class
            (_card(900), A, 0.7),  # nothing there
            ([1560, 743, 1600, 888], B, 0.6),  # a card the screen cuts off, left unlabelled
            (_card(563), A, 0.6),  # on the card no class knows
            (_card(442), C, 0.1),  # under the score threshold
            (_card(201), A, 0.5),  # a second box on a card already found
        ],
    )
    result = score_frames([frame], iou_threshold=0.5, score_threshold=0.3)
    assert {k: result[k] for k in ("boxes", "right", "wrong", "missed", "false", "edge")} == {
        "boxes": 3,
        "right": 1,
        "wrong": 1,
        "missed": 1,
        "false": 2,
        "edge": 1,
    }
    assert frame.gt_status == ["right", "wrong", "missed", "ignored"]
    assert frame.pred_status == ["right", "wrong", "false", "edge", "ignored", "below", "false"]
    assert frame.gt_match[:2] == [0, 1]


def test_average_precision_follows_the_ranking() -> None:
    """A hit, a miss, then a hit over two boxes give 1/2 x 1 + 1/2 x 2/3."""
    assert average_precision([0.9, 0.8, 0.7], [True, False, True], 2) == pytest.approx(5 / 6)
    assert average_precision([0.9], [True], 2) == pytest.approx(0.5)
    assert average_precision([], [], 3) == 0.0


def test_map_counts_low_scores_but_not_ignored_or_edge_boxes() -> None:
    """Average precision ranks every detection, skipping those on unlabelled or cut-off cards."""
    frame = _frame(
        gt=[(_card(200), A), (_card(321), B), (_card(563), -1)],
        preds=[
            (_card(200), A, 0.9),
            (_card(321), B, 0.05),  # found, if weakly
            (_card(563), B, 0.95),  # on the card no class knows
            ([0, 743, 40, 888], A, 0.99),  # a card the screen cuts off
        ],
    )
    result = score_frames([frame], score_threshold=0.3)
    assert result["map50"] == pytest.approx(1.0)
    assert result["ap50"] == {A: pytest.approx(1.0), B: pytest.approx(1.0)}
    assert result["missed"] == 1
