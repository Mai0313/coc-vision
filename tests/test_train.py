from pathlib import Path

import torch
import pytest
import lightning
from omegaconf import DictConfig, open_dict
from hydra.core.hydra_config import HydraConfig

from coc_vision.train import train


def test_train_fast_dev_run(cfg_train: DictConfig) -> None:
    """Run one train, val, and test step on CPU and populate val/acc_best."""
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.fast_dev_run = True
        cfg_train.trainer.accelerator = "cpu"

    metric_dict, _ = train(cfg_train)
    assert "val/acc_best" in metric_dict
    assert metric_dict["val/acc_best"] is not None


def test_train_seed_zero(cfg_train: DictConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Seed Lightning even when cfg.seed is 0."""
    recorded: list[tuple[int | None, bool]] = []
    real_seed = lightning.seed_everything

    def _spy_seed(seed: int | None = None, workers: bool = False, verbose: bool = True) -> int:
        recorded.append((seed, workers))
        return real_seed(seed=seed, workers=workers, verbose=verbose)

    monkeypatch.setattr(lightning, "seed_everything", _spy_seed)

    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.seed = 0
        cfg_train.trainer.fast_dev_run = True
        cfg_train.trainer.accelerator = "cpu"

    train(cfg_train)
    assert (0, True) in recorded


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_train_fast_dev_run_gpu(cfg_train: DictConfig) -> None:
    """Run one train, val, and test step on GPU."""
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.fast_dev_run = True
        cfg_train.trainer.accelerator = "gpu"
    train(cfg_train)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
@pytest.mark.slow
def test_train_epoch_gpu_amp(cfg_train: DictConfig) -> None:
    """Train one epoch on GPU with 16-mixed precision."""
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1
        cfg_train.trainer.accelerator = "gpu"
        cfg_train.trainer.precision = "16-mixed"
    train(cfg_train)


def test_train_epoch_double_val_loop(cfg_train: DictConfig) -> None:
    """Train one epoch with validation running twice per epoch."""
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1
        cfg_train.trainer.val_check_interval = 0.5
    train(cfg_train)


def test_train_resume(tmp_path: Path, cfg_train: DictConfig) -> None:
    """Train one epoch, save checkpoints, and resume for a second epoch."""
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1

    HydraConfig().set_config(cfg_train)
    train(cfg_train)

    ckpt_dir = tmp_path / "checkpoints"
    files = {p.name for p in ckpt_dir.iterdir()}
    assert "last.ckpt" in files
    assert "epoch_000.ckpt" in files

    with open_dict(cfg_train):
        cfg_train.ckpt_path = str(ckpt_dir / "last.ckpt")
        cfg_train.trainer.max_epochs = 2

    metric_dict_2, _ = train(cfg_train)

    files = {p.name for p in ckpt_dir.iterdir()}
    assert "epoch_001.ckpt" in files
    assert "epoch_002.ckpt" not in files
    assert "train/acc" in metric_dict_2
    assert "val/acc" in metric_dict_2


@pytest.mark.slow
def test_train_ddp_sim(cfg_train: DictConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate DDP training across two CPU processes."""
    # On Windows, torch's TCPStore cannot be reached at Lightning's default 127.0.0.1 and fails with "unmatched '}' in format string" (torch 2.15); localhost works on every platform.
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    HydraConfig().set_config(cfg_train)
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1
        cfg_train.trainer.accelerator = "cpu"
        cfg_train.trainer.devices = 2
        cfg_train.trainer.strategy = "ddp_spawn"
    train(cfg_train)
