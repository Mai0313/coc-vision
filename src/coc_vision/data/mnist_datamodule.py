from __future__ import annotations

from typing import Any

import torch
from lightning import LightningDataModule
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
from torchvision.datasets import MNIST


class MNISTDataModule(LightningDataModule):
    """`LightningDataModule` for the MNIST dataset."""

    def __init__(
        self,
        data_dir: str = "data/",
        train_val_test_split: tuple[int, int, int] = (55_000, 5_000, 10_000),
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        """Initialize an `MNISTDataModule`.

        Args:
            data_dir: Directory where MNIST data is stored or downloaded.
            train_val_test_split: Sizes for the train, validation, and test splits.
            batch_size: Total batch size across all devices.
            num_workers: Number of subprocesses for data loading.
            pin_memory: Whether to pin memory in data loaders.
        """
        super().__init__()

        train_val_test_split = (
            int(train_val_test_split[0]),
            int(train_val_test_split[1]),
            int(train_val_test_split[2]),
        )

        self.data_dir = data_dir
        self.train_val_test_split = train_val_test_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.save_hyperparameters(logger=False)

        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])

        self.data_train: Dataset[Any] | None = None
        self.data_val: Dataset[Any] | None = None
        self.data_test: Dataset[Any] | None = None

        self.batch_size_per_device = batch_size

    @property
    def num_classes(self) -> int:
        """Get the number of MNIST classes.

        Returns:
            The number of classes (10).
        """
        return 10

    def prepare_data(self) -> None:
        """Download MNIST data if not already present."""
        MNIST(self.data_dir, train=True, download=True)
        MNIST(self.data_dir, train=False, download=True)

    def setup(self, stage: str | None = None) -> None:
        """Load and split datasets for training, validation, and testing.

        Args:
            stage: Lightning stage (`"fit"`, `"validate"`, `"test"`, or `"predict"`).

        Raises:
            RuntimeError: If `batch_size` is not divisible by `trainer.world_size`.
        """
        if self.trainer is not None:
            if self.batch_size % self.trainer.world_size != 0:
                msg = (
                    f"Batch size ({self.batch_size}) is not divisible by "
                    f"the number of devices ({self.trainer.world_size})."
                )
                raise RuntimeError(msg)
            self.batch_size_per_device = self.batch_size // self.trainer.world_size

        if not self.data_train and not self.data_val and not self.data_test:
            trainset = MNIST(self.data_dir, train=True, transform=self.transforms)
            testset = MNIST(self.data_dir, train=False, transform=self.transforms)
            dataset = ConcatDataset(datasets=[trainset, testset])
            self.data_train, self.data_val, self.data_test = random_split(
                dataset=dataset,
                lengths=self.train_val_test_split,
                generator=torch.Generator().manual_seed(42),
            )

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the training dataloader.

        Returns:
            The training `DataLoader`.

        Raises:
            RuntimeError: If called before `setup()`.
        """
        if self.data_train is None:
            msg = "MNISTDataModule.setup() must be called before train_dataloader()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        Returns:
            The validation `DataLoader`.

        Raises:
            RuntimeError: If called before `setup()`.
        """
        if self.data_val is None:
            msg = "MNISTDataModule.setup() must be called before val_dataloader()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader.

        Returns:
            The test `DataLoader`.

        Raises:
            RuntimeError: If called before `setup()`.
        """
        if self.data_test is None:
            msg = "MNISTDataModule.setup() must be called before test_dataloader()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=False,
        )

    def predict_dataloader(self) -> DataLoader[Any]:
        """Create and return the prediction dataloader.

        Returns:
            The prediction `DataLoader`.

        Raises:
            RuntimeError: If called before `setup()`.
        """
        if self.data_test is None:
            msg = "MNISTDataModule.setup() must be called before predict_dataloader()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: str | None = None) -> None:
        """Clean up after fit, validate, test, or predict.

        Args:
            stage: Lightning stage being torn down.
        """

    def state_dict(self) -> dict[Any, Any]:
        """Return datamodule state to save in a checkpoint.

        Returns:
            A dictionary containing datamodule state.
        """
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Reload datamodule state from a checkpoint.

        Args:
            state_dict: State dictionary returned by `state_dict()`.
        """
