from typing import Any

import torch

from coc_vision.models.detect_module import DetectLitModule
from coc_vision.models.components.detect_net import DetectNet
from coc_vision.models.components.gpu_augment import _jpeg_quantize, degrade_and_jitter_batch


def test_gpu_batch_augment_preserves_shape_and_range() -> None:
    """`degrade_and_jitter_batch` runs on odd and even shapes and stays bounded in [0, 1]."""
    torch.manual_seed(0)
    empty = torch.zeros(0, 3, 64, 96)
    assert degrade_and_jitter_batch(empty).shape == (0, 3, 64, 96)

    for shape in ((8, 3, 64, 96), (6, 3, 63, 95)):
        src = torch.rand(*shape)
        out = degrade_and_jitter_batch(src)
        assert out.shape == shape
        assert torch.isfinite(out).all()
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0
        assert not torch.equal(out, src)


def test_on_after_batch_transfer_runs_gpu_augment_in_training_only() -> None:
    """`on_after_batch_transfer` augments training batches when enabled on datamodule and skips eval."""
    net = DetectNet(num_classes=3, pretrained=False)
    module = DetectLitModule(net=net, optimizer=torch.optim.Adam, scheduler=None, num_classes=3)

    class _DM:
        gpu_augment = True

    class _Trainer:
        training = True
        datamodule = _DM()
        max_epochs = 12
        current_epoch = 5

    trainer: Any = _Trainer()
    module._trainer = trainer

    clean = torch.full((4, 3, 32, 48), 0.5)
    batch = (clean.clone(), [], torch.zeros(4, dtype=torch.long), [{}] * 4)
    aug_batch = module.on_after_batch_transfer(batch, 0)
    assert not torch.equal(aug_batch[0], clean)

    module.anneal_epochs = 2
    trainer.current_epoch = 10
    anneal_batch = module.on_after_batch_transfer(batch, 0)
    assert torch.equal(anneal_batch[0], clean)
    module.anneal_epochs = 0

    trainer.training = False
    val_batch = module.on_after_batch_transfer(batch, 0)
    assert torch.equal(val_batch[0], clean)


def test_jpeg_quantize_quality_monotonic() -> None:
    """`_jpeg_quantize` preserves smooth chroma gradients at q=95 and adds stronger quantization at q=35."""
    r = torch.linspace(0.1, 0.9, 48).view(1, 1, 48).expand(1, 32, 48)
    g = torch.linspace(0.2, 0.8, 32).view(1, 32, 1).expand(1, 32, 48)
    b = torch.full((1, 32, 48), 0.45)
    x = torch.cat((r, g, b), dim=0).unsqueeze(0).expand(2, 3, 32, 48).clone()
    out = _jpeg_quantize(x, torch.tensor([95, 35]))
    assert out.shape == x.shape
    diff_hi = (x[0] - out[0]).abs()
    diff_lo = (x[1] - out[1]).abs()
    assert float(diff_hi.max()) < 0.05
    assert float(diff_lo.mean()) > float(diff_hi.mean())
