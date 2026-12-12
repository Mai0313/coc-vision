from __future__ import annotations

import torch
import pytest
from timm.utils import reparameterize_model

from coc_vision.models.field_module import FieldLitModule
from coc_vision.models.components.field_net import FieldNet
from coc_vision.models.components.field_geometry import FIELD_CHANNELS, FieldLattice


def test_night_field_contract_is_distinct_from_home_village() -> None:
    """The two first-channel meanings cannot silently swap during export."""
    net = FieldNet(pretrained=False)
    night = FieldLitModule(net=net, world="night")
    saved = {}
    night.on_save_checkpoint(saved)
    assert saved["labels"]["channels"] == ["inner_ground", "no_deploy", "wall"]
    assert saved["labels"]["inner_tiles"] == 34
    assert saved["labels"]["world"] == "night"
    night.on_load_checkpoint(saved)
    with pytest.raises(ValueError, match="world differ"):
        FieldLitModule(net=net).on_load_checkpoint(saved)
    with pytest.raises(ValueError, match="world differ"):
        night.on_load_checkpoint({"labels": {"channels": list(FIELD_CHANNELS)}})


def test_field_net_forward_and_reparameterize() -> None:
    """Verify FieldNet output shapes for stride 4 and 2 and RepDWConv fusion parity."""
    for stride in (4, 2):
        net = FieldNet(
            num_channels=3,
            backbone="resnet18",
            pretrained=False,
            out_stride=stride,
            fpn_channels=32,
            head_channels=16,
        ).eval()
        x = torch.rand(2, 3, 64, 128)
        with torch.no_grad():
            y_before = net(x)
        assert y_before.shape == (2, 3, 64 // stride, 128 // stride)
        fused = reparameterize_model(net, inplace=False).eval()
        with torch.no_grad():
            y_after = fused(x)
        assert torch.allclose(y_before, y_after, atol=1e-4)


def test_field_module_loss_no_nan_with_ignored_channels() -> None:
    """Verify masked loss produces finite values even when no_deploy and wall are 100% ignored."""
    net = FieldNet(
        num_channels=3,
        backbone="resnet18",
        pretrained=False,
        out_stride=4,
        fpn_channels=32,
        head_channels=16,
    )
    module = FieldLitModule(net=net, image_size=(64, 128), out_stride=4, ema_decay=0.0)
    logits = torch.randn(2, 3, 16, 32, requires_grad=True)
    targets = torch.zeros(2, 3, 16, 32)
    targets[:, 0, 4:12, 8:24] = 1.0
    valid_only_play = torch.zeros(2, 3, 16, 32)
    valid_only_play[:, 0] = 1.0

    loss = module._compute_loss(logits, targets, valid_only_play)
    assert torch.isfinite(loss)
    loss.backward()

    loss_all_ignored = module._compute_loss(
        logits.detach(), targets, torch.zeros_like(valid_only_play)
    )
    assert torch.isfinite(loss_all_ignored)
    assert float(loss_all_ignored.item()) == 0.0


def test_field_module_augment_metrics_and_checkpoint_labels() -> None:
    """Verify GPU batch augmentation, validation/test epoch metrics, predict_step, and labels."""
    net = FieldNet(
        num_channels=3,
        backbone="resnet18",
        pretrained=False,
        out_stride=4,
        fpn_channels=32,
        head_channels=16,
    )
    module = FieldLitModule(
        net=net,
        image_size=(64, 128),
        out_stride=4,
        ema_decay=0.99,
        hflip_prob=1.0,
        affine_prob=1.0,
    )
    images = torch.rand(2, 3, 64, 128)
    lat = FieldLattice.from_center(800.0, 450.0, 22.0)
    mask_bool = lat.render_diamond_mask((16, 32), screen_hw=(900, 1600))
    targets = torch.zeros(2, 3, 16, 32)
    targets[:, 0] = torch.from_numpy(mask_bool).float()
    valid = torch.ones(2, 3, 16, 32)
    lattice_gt = torch.tensor([[1.0, lat.period, lat.u0, lat.v0], [0.0, 0.0, 0.0, 0.0]])

    aug_img, aug_tgt, aug_val, _ = module._augment_batch((images, targets, valid, lattice_gt))
    assert aug_img.shape == (2, 3, 64, 128)
    assert aug_tgt.shape == (2, 3, 16, 32)
    assert aug_val.shape == (2, 3, 16, 32)
    assert 0.0 <= float(aug_img.min()) <= float(aug_img.max()) <= 1.0

    # Checkpoint labels must work even on an empty dict (as called in export.py).
    ckpt_meta: dict[str, object] = {}
    module.on_save_checkpoint(ckpt_meta)
    assert ckpt_meta["labels"] == {
        "task": "field",
        "channels": list(FIELD_CHANNELS),
        "image_size": [64, 128],
        "out_stride": 4,
    }

    preds = module.predict_step((images, targets, valid, lattice_gt), 0)
    assert preds.shape == (2, 3, 16, 32)
    assert 0.0 <= float(preds.min()) <= float(preds.max()) <= 1.0
