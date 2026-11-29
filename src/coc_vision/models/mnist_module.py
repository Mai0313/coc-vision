from __future__ import annotations

from typing import TYPE_CHECKING
import functools

import torch
from torch import nn
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy

if TYPE_CHECKING:
    from collections.abc import Callable

    from lightning.pytorch.utilities.types import OptimizerLRScheduler


class MNISTLitModule(LightningModule):
    """Example `LightningModule` for MNIST classification."""

    def __init__(
        self,
        net: nn.Module,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., torch.optim.lr_scheduler.LRScheduler] | None,
        compile: bool = False,  # noqa: A002
    ) -> None:
        """Initialize an `MNISTLitModule`.

        Args:
            net: The neural network module to train.
            optimizer: Partial or callable that builds an optimizer given `params`.
            scheduler: Optional partial or callable that builds an LR scheduler given `optimizer`.
            compile: Whether to compile `net` with `torch.compile` during fit setup.
        """
        super().__init__()

        self.save_hyperparameters(logger=False, ignore=["net", "optimizer", "scheduler"])

        self.net = net
        self._optimizer_factory: Callable[..., torch.optim.Optimizer] = (
            functools.partial(optimizer.func, *optimizer.args, **optimizer.keywords)
            if isinstance(optimizer, functools.partial)
            else optimizer
        )
        self._scheduler_factory: Callable[..., torch.optim.lr_scheduler.LRScheduler] | None = (
            functools.partial(scheduler.func, *scheduler.args, **scheduler.keywords)
            if isinstance(scheduler, functools.partial)
            else scheduler
        )
        self._compile = compile

        self.criterion = nn.CrossEntropyLoss()

        self.train_acc = Accuracy(task="multiclass", num_classes=10)
        self.val_acc = Accuracy(task="multiclass", num_classes=10)
        self.test_acc = Accuracy(task="multiclass", num_classes=10)

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.val_acc_best = MaxMetric()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through `self.net`.

        Args:
            x: A tensor of input images.

        Returns:
            A tensor of logits.
        """
        return self.net(x)

    def on_train_start(self) -> None:
        """Reset validation metrics so sanity-check results are not retained."""
        self.val_loss.reset()
        self.val_acc.reset()
        self.val_acc_best.reset()

    def model_step(
        self, batch: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform a single model step on a batch.

        Args:
            batch: Tuple of input image tensors and target label tensors.

        Returns:
            Tuple of `(loss, preds, targets)`.
        """
        x, y = batch
        logits = self.forward(x)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        return loss, preds, y

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Perform a single training step.

        Args:
            batch: Tuple of input image tensors and target label tensors.
            batch_idx: Index of the current batch.

        Returns:
            Loss tensor for backpropagation.
        """
        loss, preds, targets = self.model_step(batch)

        self.train_loss(loss)
        self.train_acc(preds, targets)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def on_train_epoch_end(self) -> None:
        """Lightning hook called when a training epoch ends."""

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """Perform a single validation step.

        Args:
            batch: Tuple of input image tensors and target label tensors.
            batch_idx: Index of the current batch.
        """
        loss, preds, targets = self.model_step(batch)

        self.val_loss(loss)
        self.val_acc(preds, targets)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        """Update and log the best validation accuracy seen so far."""
        acc = self.val_acc.compute()
        self.val_acc_best(acc)
        self.log("val/acc_best", self.val_acc_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """Perform a single test step.

        Args:
            batch: Tuple of input image tensors and target label tensors.
            batch_idx: Index of the current batch.
        """
        loss, preds, targets = self.model_step(batch)

        self.test_loss(loss)
        self.test_acc(preds, targets)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self) -> None:
        """Lightning hook called when a test epoch ends."""

    def predict_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Perform a single prediction step.

        Args:
            batch: Either a `(images, targets)` tuple or an unlabeled tensor of input images.
            batch_idx: Index of the current batch.
            dataloader_idx: Index of the current dataloader.

        Returns:
            Dictionary with `"logits"` and `"preds"` tensors.
        """
        x = batch if isinstance(batch, torch.Tensor) else batch[0]
        logits = self.forward(x)
        preds = torch.argmax(logits, dim=1)
        return {"logits": logits, "preds": preds}

    def setup(self, stage: str) -> None:
        """Compile the underlying network when fitting with `compile=True`.

        Args:
            stage: Lightning stage (`"fit"`, `"validate"`, `"test"`, or `"predict"`).
        """
        if self._compile and stage == "fit":
            self.net.compile()

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Configure optimizers and optional learning-rate scheduler.

        Returns:
            Optimizer and optional LR scheduler configuration for Lightning.
        """
        optimizer = self._optimizer_factory(params=self.parameters())
        if self._scheduler_factory is not None:
            scheduler = self._scheduler_factory(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}
