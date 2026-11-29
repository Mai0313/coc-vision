from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
import pytest

from coc_vision.models.card_module import CardLitModule
from coc_vision.models.components.card_net import CardNet

_LABELS = {
    "classes": [
        {"index": 0, "en": "Archer", "world": "day"},
        {"index": 1, "en": "Baby Dragon", "world": "day"},
        {"index": 2, "en": "Baby Dragon", "world": "night"},
    ]
}


@pytest.mark.parametrize("backbone", ["resnet18", "mobilenet_v3_small"])
def test_card_net_resizes_the_head(backbone: str) -> None:
    """The backbone's last linear layer is replaced by one with the class count."""
    net = CardNet(num_classes=7, backbone=backbone, pretrained=False).eval()
    with torch.no_grad():
        out = net(torch.rand(2, 3, 64, 48))
    assert out.shape == (2, 7)
    assert [m for m in net.modules() if isinstance(m, nn.Linear)][-1].out_features == 7


def _module(num_classes: int = 3) -> CardLitModule:
    return CardLitModule(
        net=CardNet(num_classes=num_classes, pretrained=False),
        optimizer=torch.optim.Adam,
        scheduler=None,
        num_classes=num_classes,
    )


def test_restrict_masks_the_other_village() -> None:
    """Classes of the card's other village can never win."""
    module = _module()
    logits = torch.tensor([[0.0, 1.0, 5.0], [0.0, 1.0, 5.0]])
    world = torch.tensor([0, 1])
    assert torch.equal(module.restrict(logits, world), logits)  # no label map yet
    module.set_labels(_LABELS)
    masked = module.restrict(logits, world)
    assert masked.argmax(dim=1).tolist() == [1, 2]
    assert torch.isinf(masked[0, 2])
    assert torch.isinf(masked[1, :2]).all()


def test_set_labels_rejects_a_class_count_mismatch() -> None:
    """A label map for another class count is refused."""
    with pytest.raises(ValueError, match="classes"):
        _module(num_classes=4).set_labels(_LABELS)


def test_label_map_rides_in_the_checkpoint() -> None:
    """The label map is saved into and restored from the checkpoint dictionary."""
    module = _module()
    module.set_labels(_LABELS)
    checkpoint: dict[str, Any] = {}
    module.on_save_checkpoint(checkpoint)
    assert checkpoint["labels"] == _LABELS
    fresh = _module()
    fresh.on_load_checkpoint(checkpoint)
    assert fresh.labels == _LABELS
    assert fresh.class_world.tolist() == [0, 0, 1]


def test_predict_step_restricts_when_the_batch_carries_villages() -> None:
    """Prediction masks by village for labelled batches and returns raw logits otherwise."""
    module = _module().eval()
    module.set_labels(_LABELS)
    x = torch.rand(2, 3, 64, 48)
    with torch.no_grad():
        plain = module.predict_step(x, 0)
        masked = module.predict_step((x, torch.tensor([0, 1]), torch.tensor([0, 1])), 0)
    assert plain["probs"].shape == (2, 3)
    assert masked["preds"][1].item() == 2
    assert masked["probs"][0, 2].item() == 0.0


class _FixedLogits(nn.Module):
    """Return the same logits for every batch, whatever the images."""

    logits: torch.Tensor

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits[: x.shape[0]]


def test_review_keeps_wrong_cards_ahead_of_unsure_right_ones() -> None:
    """A wrong card goes before a right one even when the right one is less sure."""
    probs = torch.tensor([[0.34, 0.33, 0.33], [0.40, 0.60, 0.0]])  # right but unsure, then wrong
    module = CardLitModule(
        net=_FixedLogits(probs.clamp_min(1e-6).log()),
        optimizer=torch.optim.Adam,
        scheduler=None,
        num_classes=3,
        review_limit=1,
    )
    module.set_labels({"classes": [{"en": n, "world": "day"} for n in "abc"]})
    module._trainer = SimpleNamespace(test_dataloaders=SimpleNamespace(batch_size=2))  # ty: ignore[invalid-assignment]
    module.on_test_epoch_start()
    module.test_step((torch.rand(2, 3, 8, 6), torch.tensor([0, 0]), torch.tensor([0, 0])), 0)
    assert [(right, i) for right, _, i, _ in module._hardest] == [(False, 1)]
