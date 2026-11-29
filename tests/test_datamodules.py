from pathlib import Path

import torch
import pytest

from lightning_hydra_template.data.mnist_datamodule import MNISTDataModule


@pytest.mark.parametrize("batch_size", [16, 32])
def test_mnist_datamodule(synthetic_mnist_dir: Path, batch_size: int) -> None:
    """Load synthetic MNIST splits offline and yield expected batch shapes and dtypes."""
    dm = MNISTDataModule(
        data_dir=str(synthetic_mnist_dir),
        train_val_test_split=(128, 32, 32),
        batch_size=batch_size,
    )
    dm.prepare_data()

    assert dm.data_train is None
    assert dm.data_val is None
    assert dm.data_test is None
    assert (synthetic_mnist_dir / "MNIST" / "raw").exists()

    with pytest.raises(RuntimeError, match="setup"):
        dm.train_dataloader()

    dm.setup()
    assert dm.data_train is not None
    assert dm.data_val is not None
    assert dm.data_test is not None

    train_len = len(dm.data_train)
    val_len = len(dm.data_val)
    test_len = len(dm.data_test)
    assert (train_len, val_len, test_len) == (128, 32, 32)
    assert train_len + val_len + test_len == 192

    assert dm.train_dataloader()
    assert dm.val_dataloader()
    assert dm.test_dataloader()

    x, y = next(iter(dm.train_dataloader()))
    assert x.shape == (batch_size, 1, 28, 28)
    assert y.shape == (batch_size,)
    assert x.dtype == torch.float32
    assert y.dtype == torch.int64
