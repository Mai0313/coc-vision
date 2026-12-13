from typing import Any
from pathlib import Path

import torch
import pytest
from timm.utils import reparameterize_model

from coc_vision.models.detect_module import DetectLitModule
from coc_vision.models.components.detect_net import DetectNet, RepDWConv

_LABELS = {
    "classes": [
        {"index": 0, "key": "day/Archer", "en": "Archer", "world": "day"},
        {"index": 1, "key": "day/Baby Dragon", "en": "Baby Dragon", "world": "day"},
        {"index": 2, "key": "night/BB Baby Dragon", "en": "Baby Dragon", "world": "night"},
    ]
}


def _net(max_detections: int = 100, min_score: float = 0.05) -> DetectNet:
    return DetectNet(
        num_classes=3, pretrained=False, max_detections=max_detections, min_score=min_score
    ).eval()


def test_decode_reads_the_box_and_classes_at_each_peak() -> None:
    """A heatmap peak becomes a detection with the box its cell predicts and its cell's logits."""
    net = _net(max_detections=5, min_score=0.05)
    heat = torch.full((1, 1, 8, 12), -10.0)
    heat[0, 0, 2, 3] = 5.0
    heat[0, 0, 2, 4] = 4.0  # beside a stronger cell, so not a peak
    box = torch.zeros(1, 4, 8, 12)
    box[0, :, 2, 3] = torch.tensor([8.0, 16.0, 24.0, 32.0])
    cls = torch.zeros(1, 3, 8, 12)
    cls[0, 1, 2, 3] = 7.0
    boxes, scores, logits = net.decode((heat, box, cls), height=64, width=96)
    assert boxes.shape == (1, 5, 4)
    # The cell's centre is (3.5 x 8, 2.5 x 8) = (28, 20) in a 96 x 64 input.
    assert boxes[0, 0].tolist() == pytest.approx([20 / 96, 4 / 64, 52 / 96, 52 / 64])
    assert scores[0, 0].item() == pytest.approx(torch.sigmoid(torch.tensor(5.0)).item())
    assert logits[0, 0].argmax().item() == 1
    # Every other row scores under min_score and is all zero.
    assert not scores[0, 1:].any()
    assert not boxes[0, 1:].any()
    assert not logits[0, 1:].any()


def test_decode_drops_a_box_that_overlaps_a_stronger_one() -> None:
    """Two peaks boxing the same object yield one detection; a peak elsewhere keeps its own."""
    net = _net(max_detections=5, min_score=0.05)
    heat = torch.full((1, 1, 8, 12), -10.0)
    box = torch.zeros(1, 4, 8, 12)
    # Cells (2, 3) and (2, 5), centred at x 28 and 44, both box x 8 to 56 and y 4 to 36.
    heat[0, 0, 2, 3], box[0, :, 2, 3] = 5.0, torch.tensor([20.0, 16.0, 28.0, 16.0])
    heat[0, 0, 2, 5], box[0, :, 2, 5] = 4.0, torch.tensor([36.0, 16.0, 12.0, 16.0])
    heat[0, 0, 6, 10], box[0, :, 6, 10] = 3.0, torch.tensor([8.0, 8.0, 8.0, 8.0])
    _, scores, _ = net.decode((heat, box, torch.zeros(1, 3, 8, 12)), height=64, width=96)
    expected = [torch.sigmoid(torch.tensor(v)).item() for v in (5.0, 0.0, 3.0)]
    assert scores[0, :3].tolist() == pytest.approx([expected[0], 0.0, expected[2]])


def test_forward_returns_a_fixed_number_of_detections() -> None:
    """The network maps a batch of images to boxes in [0, 1], scores and per-class logits."""
    net = _net(max_detections=7, min_score=0.0)
    with torch.no_grad():
        boxes, scores, logits = net(torch.rand(2, 3, 64, 96))
    assert boxes.shape == (2, 7, 4)
    assert scores.shape == (2, 7)
    assert logits.shape == (2, 7, 3)
    assert ((boxes >= 0) & (boxes <= 1)).all()
    assert (scores[:, :-1] >= scores[:, 1:]).all()


def _module() -> DetectLitModule:
    return DetectLitModule(net=_net(), optimizer=torch.optim.Adam, scheduler=None, num_classes=3)


def test_restrict_masks_the_other_village() -> None:
    """Classes of the screen's other village can never win."""
    module = _module()
    logits = torch.tensor([[[0.0, 1.0, 5.0]], [[0.0, 1.0, 5.0]]])
    world = torch.tensor([0, 1])
    assert torch.equal(module.restrict(logits, world), logits)  # no label map yet
    module.set_labels(_LABELS)
    assert module.restrict(logits, world).argmax(dim=2).flatten().tolist() == [1, 2]


def test_loss_falls_when_the_maps_agree_with_the_targets() -> None:
    """Training a few steps on one screen lowers the loss, so the targets and losses line up."""
    torch.manual_seed(0)
    module = _module().train()
    images = torch.rand(2, 3, 64, 96)
    targets = [
        {"boxes": torch.tensor([[0.1, 0.4, 0.4, 0.9]]), "labels": torch.tensor([1])},
        {
            "boxes": torch.tensor([[0.5, 0.2, 0.9, 0.8], [0.0, 0.0, 0.2, 0.3]]),
            "labels": torch.tensor([2, -1]),
        },
    ]
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
    losses = []
    for _ in range(15):
        loss = module._loss(module.net.maps(images), targets, 64, 96)
        assert all(torch.isfinite(v) for v in loss.values())
        optimizer.zero_grad()
        loss["loss"].backward()
        optimizer.step()
        losses.append(float(loss["loss"]))
    assert losses[-1] < losses[0] / 2


def test_label_map_and_output_description_ride_in_the_checkpoint() -> None:
    """The label map is saved with a description of the outputs and restored without it."""
    module = _module()
    module.set_labels(_LABELS)
    checkpoint: dict[str, Any] = {}
    module.on_save_checkpoint(checkpoint)
    assert checkpoint["labels"]["classes"] == _LABELS["classes"]
    assert checkpoint["labels"]["output"]["max_detections"] == module.net.max_detections
    restored = _module()
    restored.on_load_checkpoint(checkpoint)
    assert restored.labels == _LABELS
    assert restored.class_world.tolist() == [0, 0, 1]


_VILLAGE_LABELS = {
    "classes": [
        {"index": 0, "key": "day/Archer", "en": "Archer", "world": "day"},
        {
            "index": 1,
            "key": "day/Cannon_1",
            "name": "Cannon",
            "en": "Cannon",
            "world": "day",
            "kind": "building",
            "levels": [1, 1],
        },
        {
            "index": 2,
            "key": "day/Cannon_2-3",
            "name": "Cannon",
            "en": "Cannon",
            "world": "day",
            "kind": "building",
            "levels": [2, 3],
        },
    ]
}


def test_a_box_nobody_is_charged_for_teaches_no_background() -> None:
    """Heat inside a box labelled -1 costs nothing, while the same heat with no box there is a false centre."""
    module = _module()
    heat = torch.full((1, 1, 8, 12), -6.0)
    heat[0, 0, 2:6, 2:6] = 3.0
    maps = (heat, torch.ones(1, 4, 8, 12), torch.zeros(1, 3, 8, 12))
    ignored = [{"boxes": torch.tensor([[0.1, 0.2, 0.55, 0.8]]), "labels": torch.tensor([-1])}]
    empty = [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}]
    assert (
        module._loss(maps, ignored, 64, 96)["heat"]
        < module._loss(maps, empty, 64, 96)["heat"] / 10
    )


def _frame_batch(scope: str, labels: list[int]) -> tuple[Any, ...]:
    targets = [{"boxes": torch.tensor([[0.1, 0.1, 0.3, 0.3]]), "labels": torch.tensor(labels)}]
    metas = [{"id": "s", "size": (100, 100), "scope": scope}]
    return torch.zeros(1, 3, 64, 64), targets, torch.tensor([0]), metas


def _decoded(cls: int) -> tuple[torch.Tensor, ...]:
    boxes = torch.tensor([[[0.1, 0.1, 0.3, 0.3]]])
    logits = torch.full((1, 1, 3), -9.0)
    logits[0, 0, cls] = 9.0
    return boxes, torch.tensor([[0.9]]), logits


def test_a_screen_is_scored_only_on_the_classes_its_labels_cover() -> None:
    """A building found on a unit exam is not a false box, and a unit found on a building exam is not either."""
    module = _module()
    module.set_labels(_VILLAGE_LABELS)
    assert not len(module._frames_of(_decoded(1), _frame_batch("units", [0]))[0].boxes)
    assert len(module._frames_of(_decoded(0), _frame_batch("units", [0]))[0].boxes) == 1
    assert not len(module._frames_of(_decoded(0), _frame_batch("buildings", [1]))[0].boxes)
    assert len(module._frames_of(_decoded(2), _frame_batch("buildings", [1]))[0].boxes) == 1
    # A screen carrying both kinds masks out the other kind's ground-truth boxes too.
    assert module._frames_of(_decoded(2), _frame_batch("buildings", [0]))[
        0
    ].gt_labels.tolist() == [-1]
    assert module._frames_of(_decoded(0), _frame_batch("units", [1]))[0].gt_labels.tolist() == [-1]


def test_building_types_count_a_wrong_level_as_the_right_building() -> None:
    """Scored by type, a Cannon found at the wrong level is right; scored by class it is wrong."""
    module = _module()
    module.set_labels(_VILLAGE_LABELS)
    module._frames = module._frames_of(_decoded(2), _frame_batch("buildings", [1]))
    module.log = lambda *args, **kwargs: None  # type: ignore[method-assign]
    types = module._building_types()
    assert types is not None
    assert (types["right"], types["wrong"]) == (1, 0)
    assert module._name(2) == "Cannon 2-3"


def test_targeted_exam_keeps_other_levels_but_excludes_other_building_types() -> None:
    """Only a tower is labelled on an own-village tower exam."""
    module = _module()
    classes = [dict(c) for c in _VILLAGE_LABELS["classes"]]
    classes[0].update(kind="building", name="Clock Tower", world="day")
    module.set_labels({"classes": classes})
    batch = _frame_batch("buildings", [1])
    batch[3][0]["target"] = 1
    assert not len(module._frames_of(_decoded(0), batch)[0].boxes)
    assert module._frames_of(_decoded(2), batch)[0].labels.tolist() == [2]


def test_forward_matches_decode_on_maps() -> None:
    """Sparse top-k classification inside `forward` produces the exact same detections as `decode(maps(x))`."""
    net = _net(max_detections=7, min_score=0.0)
    x = torch.rand(2, 3, 64, 96)
    with torch.no_grad():
        fwd = net(x)
        dec = net.decode(net.maps(x), 64, 96)
    for a, b in zip(fwd, dec, strict=True):
        assert torch.allclose(a, b, atol=1e-5)


def test_legacy_coupled_head_and_custom_variants_build_cleanly() -> None:
    """`decoupled=False` retains legacy keys; `detail_fusion` and `reparam_head` fuse losslessly."""
    x = torch.rand(1, 3, 64, 96)
    legacy = DetectNet(num_classes=3, pretrained=False, decoupled=False, max_detections=7).eval()
    keys = set(legacy.state_dict())
    assert any(k.startswith("fpn.") for k in keys)
    assert any(k.startswith("tower.") for k in keys)
    with torch.no_grad():
        assert legacy(x)[0].shape == (1, 7, 4)

    custom = DetectNet(
        num_classes=3,
        backbone="mobilenetv4_conv_small.e2400_r224_in1k",
        pretrained=False,
        decoupled=True,
        detail_fusion=True,
        reparam_head=True,
        max_detections=7,
        min_score=0.0,
    ).eval()
    # Exercise RepDWConv running stats minimally so fused conv scales match.
    custom.train()
    _ = custom.maps(torch.rand(2, 3, 64, 96))
    custom.eval()
    fused = reparameterize_model(custom, inplace=False).eval()
    assert isinstance(fused, DetectNet)
    assert any(isinstance(m, RepDWConv) and m.fused is not None for m in fused.modules())
    with torch.no_grad():
        custom_maps = custom.maps(x)
        fused_maps = fused.maps(x)
        assert all(m.abs().max() > 0 for m in custom_maps)
        for a, b in zip(custom_maps, fused_maps, strict=True):
            assert torch.allclose(a, b, atol=1e-5)
        for a, b in zip(custom(x), fused(x), strict=True):
            assert torch.allclose(a, b, atol=1e-5)


def test_type_loss_and_sigma_floor_lower_loss_over_steps() -> None:
    """Enabling coarse marginal type loss and wider sigma floor trains cleanly."""
    torch.manual_seed(0)
    net = DetectNet(num_classes=3, pretrained=False, detail_fusion=True, reparam_head=True).train()
    module = DetectLitModule(
        net=net,
        optimizer=torch.optim.Adam,
        scheduler=None,
        num_classes=3,
        type_loss_weight=0.35,
        min_sigma_scale=0.75,
        label_smoothing=0.01,
    ).train()
    module.set_labels(_VILLAGE_LABELS)
    images = torch.rand(2, 3, 64, 96)
    targets = [
        {"boxes": torch.tensor([[0.1, 0.4, 0.4, 0.9]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[0.5, 0.2, 0.9, 0.8]]), "labels": torch.tensor([2])},
    ]
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
    losses = []
    for _ in range(10):
        loss = module._loss(module.net.maps(images), targets, 64, 96)
        assert all(torch.isfinite(v) for v in loss.values())
        optimizer.zero_grad()
        loss["loss"].backward()
        optimizer.step()
        losses.append(float(loss["loss"]))
    assert losses[-1] < losses[0]


def test_quality_focal_ciou_and_ema_save_smoothed_weights() -> None:
    """`quality_focal`, `ciou_loss`, and `ema_decay` update EMA and restore both EMA and online weights cleanly."""
    torch.manual_seed(0)
    net = DetectNet(num_classes=3, pretrained=False, detail_fusion=True, reparam_head=True)
    module = DetectLitModule(
        net=net,
        optimizer=torch.optim.Adam,
        scheduler=None,
        num_classes=3,
        quality_focal=True,
        ciou_loss=True,
        ema_decay=0.9,
        type_loss_weight=0.35,
        min_sigma_scale=0.75,
        label_smoothing=0.01,
    ).train()
    module.set_labels(_VILLAGE_LABELS)
    module.setup("fit")
    module.on_fit_start()
    ema = module.__dict__["_ema"]
    assert ema is not None
    assert "net" in {k.split(".")[0] for k in module.state_dict()}
    assert "_ema" not in dict(module.named_modules())

    images = torch.rand(2, 3, 64, 96)
    targets = [
        {"boxes": torch.tensor([[0.1, 0.4, 0.4, 0.9]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[0.5, 0.2, 0.9, 0.8]]), "labels": torch.tensor([2])},
    ]
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
    losses = []
    for step in range(8):
        loss = module._loss(module.net.maps(images), targets, 64, 96)
        assert all(torch.isfinite(v) for v in loss.values())
        optimizer.zero_grad()
        loss["loss"].backward()
        optimizer.step()
        module.on_train_batch_end(None, None, step)
        losses.append(float(loss["loss"]))
    assert losses[-1] < losses[0]
    assert module.__dict__["_ema_updates"] == 8

    # Saved checkpoint puts EMA weights in `net.*` while keeping online weights for resume.
    assert module.net.heat.bias is not None
    with torch.no_grad():
        module.net.heat.bias.fill_(9.0)
    ckpt: dict[str, Any] = {
        "state_dict": {f"net.{k}": v.clone() for k, v in module.net.state_dict().items()}
    }
    module.on_save_checkpoint(ckpt)
    assert torch.allclose(ckpt["state_dict"]["net.heat.bias"], ema.heat.bias)
    assert float(ckpt["state_dict"]["net.heat.bias"].item()) != 9.0

    # Post-fit evaluation helpers prefer `_ema`, and loading another checkpoint clears stale `_ema`.
    assert module._eval_net() is ema
    module.on_load_checkpoint(ckpt)
    assert module.__dict__["_ema"] is None
    assert module._eval_net() is module.net

    # Resuming `fit` restores EMA into `_ema`, online weights into `net`, and `_ema_updates`.
    resumed = DetectLitModule(
        net=DetectNet(num_classes=3, pretrained=False, detail_fusion=True, reparam_head=True),
        optimizer=torch.optim.Adam,
        scheduler=None,
        num_classes=3,
        quality_focal=True,
        ciou_loss=True,
        ema_decay=0.9,
        type_loss_weight=0.35,
        min_sigma_scale=0.75,
        label_smoothing=0.01,
    )
    resumed.setup("fit")
    resumed.on_load_checkpoint(ckpt)
    assert resumed.__dict__["_ema"] is None
    resumed.load_state_dict(ckpt["state_dict"], strict=True)
    resumed.on_fit_start()
    resumed_ema = resumed.__dict__["_ema"]
    assert resumed_ema is not None
    assert resumed._eval_net() is resumed_ema
    assert torch.allclose(resumed_ema.heat.bias, ema.heat.bias)
    assert resumed.net.heat.bias is not None
    assert float(resumed.net.heat.bias.item()) == pytest.approx(9.0)
    assert resumed.__dict__["_ema_updates"] == 8


_THREE_WAY_LABELS = {
    "classes": [
        *_VILLAGE_LABELS["classes"],
        {
            "index": 3,
            "key": "day/bubble/day_gold",
            "name": "Gold",
            "en": "Gold",
            "world": "day",
            "kind": "bubble",
            "full": False,
        },
        {
            "index": 4,
            "key": "day/bubble/day_boat_notice",
            "name": "BoatNotice",
            "en": "Boat",
            "world": "day",
            "kind": "bubble",
            "full": False,
        },
        {
            "index": 5,
            "key": "day/bubble/day_elixir_full",
            "name": "Elixir",
            "en": "Elixir",
            "world": "day",
            "kind": "bubble",
            "full": True,
        },
    ]
}


def test_bubble_scope_filtering_and_name_formatting() -> None:
    """Three-way scope masks isolate units, buildings, and bubbles independently."""
    net = DetectNet(num_classes=6, pretrained=False, max_detections=5, min_score=0.05).eval()
    module = DetectLitModule(net=net, optimizer=torch.optim.Adam, scheduler=None, num_classes=6)
    module.set_labels(_THREE_WAY_LABELS)
    assert module._name(3) == "Gold"
    assert module._name(4) == "Boat Notice"
    assert module._name(5) == "Elixir (Full)"

    def dec(cls_idx: int) -> tuple[torch.Tensor, ...]:
        logits = torch.full((1, 1, 6), -9.0)
        logits[0, 0, cls_idx] = 9.0
        return torch.tensor([[[0.1, 0.1, 0.3, 0.3]]]), torch.tensor([[0.9]]), logits

    assert not len(module._frames_of(dec(3), _frame_batch("units", [0]))[0].boxes)
    assert not len(module._frames_of(dec(3), _frame_batch("buildings", [1]))[0].boxes)
    assert len(module._frames_of(dec(3), _frame_batch("bubbles", [3]))[0].boxes) == 1
    assert module._frames_of(dec(3), _frame_batch("bubbles", [1]))[0].gt_labels.tolist() == [-1]


def test_anneal_epochs_and_teacher_soft_distillation(tmp_path: Path) -> None:
    """`anneal_epochs` disables augmentation near the end of fit, and teacher KD keeps checkpoints clean."""
    torch.manual_seed(0)
    teacher = DetectNet(num_classes=3, pretrained=False)
    ckpt_path = tmp_path / "teacher.ckpt"
    torch.save({"state_dict": {f"net.{k}": v for k, v in teacher.state_dict().items()}}, ckpt_path)

    student = DetectNet(num_classes=3, pretrained=False)
    teacher_holder = DetectNet(num_classes=3, pretrained=False)
    module = DetectLitModule(
        net=student,
        optimizer=torch.optim.Adam,
        scheduler=None,
        num_classes=3,
        anneal_epochs=2,
        teacher_net=teacher_holder,
        teacher_ckpt=str(ckpt_path),
        distill_weight=0.5,
        distill_temp=2.0,
    )
    module.setup("fit")
    module.on_fit_start()
    assert "_teacher" not in dict(module.named_modules())
    assert all(k.startswith("net.") for k in module.state_dict())

    images = torch.rand(2, 3, 64, 96)
    targets = [
        {"boxes": torch.tensor([[0.1, 0.4, 0.4, 0.9]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[0.5, 0.2, 0.9, 0.8]]), "labels": torch.tensor([2])},
    ]
    module.log = lambda *args, **kwargs: None  # type: ignore[method-assign]
    loss = module.training_step((images, targets, torch.tensor([0, 0]), [{}, {}]), 0)
    assert torch.isfinite(loss)

    class _DummyDM:
        def __init__(self) -> None:
            self.calls: list[bool] = []

        def set_augment(self, enabled: bool) -> None:
            self.calls.append(enabled)

    class _DummyTrainer:
        max_epochs = 5
        current_epoch = 2
        datamodule = _DummyDM()

    trainer: Any = _DummyTrainer()
    module._trainer = trainer
    module.on_train_epoch_start()
    trainer.current_epoch = 3
    module.on_train_epoch_start()
    assert trainer.datamodule.calls == [True, False]
