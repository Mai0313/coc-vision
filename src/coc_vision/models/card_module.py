from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from pathlib import Path
import functools
from collections import Counter

from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy

if TYPE_CHECKING:
    from collections.abc import Callable

    from lightning.pytorch.utilities.types import OptimizerLRScheduler

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
WORLDS = ("day", "night")


class CardLitModule(LightningModule):
    """Classify battle cards into units, with the choice restricted to the card's village.

    The module keeps the label map (one entry per class: names, village, data ids) in every checkpoint it saves, so export can write it beside the ONNX model. Testing writes a report of the per-unit accuracy and the confusions, and a review sheet of the cards with the lowest probability on their true unit (the wrong ones first), into the run's output directory.

    Args:
        net: The network; takes `[0, 1]` RGB images and returns logits.
        optimizer: Partial that builds an optimizer given `params`.
        scheduler: Optional partial that builds an LR scheduler given `optimizer`.
        num_classes: Number of unit classes.
        label_smoothing: Label smoothing of the cross-entropy loss.
        compile: Whether to compile `net` with `torch.compile` during fit setup.
        review_limit: Number of cards on the review sheet: those with the lowest probability on their true unit.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        net: nn.Module,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., torch.optim.lr_scheduler.LRScheduler] | None,
        num_classes: int,
        label_smoothing: float = 0.1,
        compile: bool = False,  # noqa: A002
        review_limit: int = 60,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net", "optimizer", "scheduler"])
        self.net = net
        self._optimizer_factory = (
            functools.partial(optimizer.func, *optimizer.args, **optimizer.keywords)
            if isinstance(optimizer, functools.partial)
            else optimizer
        )
        self._scheduler_factory = (
            functools.partial(scheduler.func, *scheduler.args, **scheduler.keywords)
            if isinstance(scheduler, functools.partial)
            else scheduler
        )
        self._compile = compile
        self.num_classes = num_classes
        self.review_limit = review_limit
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.labels: dict[str, Any] | None = None
        self.register_buffer(
            "class_world", torch.zeros(num_classes, dtype=torch.long), persistent=False
        )

        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc_world = Accuracy(task="multiclass", num_classes=num_classes)
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_acc_best = MaxMetric()
        self._test: dict[str, list[torch.Tensor]] = {}
        self._hardest: list[tuple[bool, float, int, torch.Tensor]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the class logits of a batch of `[0, 1]` RGB images.

        Args:
            x: A `(batch, 3, height, width)` tensor.

        Returns:
            A `(batch, num_classes)` tensor of logits.
        """
        return self.net(x)

    def set_labels(self, labels: dict[str, Any] | None) -> None:
        """Adopt a label map and the village of every class it lists.

        Args:
            labels: The label map, as the datamodule's `labels` builds it.

        Raises:
            ValueError: If the map lists a different number of classes than the network has.
        """
        self.labels = labels
        if labels is None:
            return
        classes = labels["classes"]
        if len(classes) != self.num_classes:
            msg = (
                f"The label map lists {len(classes)} classes but the model has {self.num_classes}."
            )
            raise ValueError(msg)
        world = torch.tensor([WORLDS.index(c["world"]) for c in classes], dtype=torch.long)
        self.class_world = world.to(self.class_world.device)

    def restrict(self, logits: torch.Tensor, world: torch.Tensor) -> torch.Tensor:
        """Mask the logits of classes from the other village.

        Args:
            logits: A `(batch, num_classes)` tensor.
            world: A `(batch,)` tensor, 0 for day and 1 for night.

        Returns:
            The logits with the other village's classes at negative infinity.
        """
        if self.labels is None:
            return logits
        other = self.class_world.unsqueeze(0) != world.unsqueeze(1)
        return logits.masked_fill(other, float("-inf"))

    def setup(self, stage: str) -> None:
        """Take the label map from the datamodule and compile the network if asked.

        Args:
            stage: Lightning stage (`"fit"`, `"validate"`, `"test"`, or `"predict"`).
        """
        datamodule = getattr(self.trainer, "datamodule", None) if self._trainer else None
        labels = getattr(datamodule, "labels", None)
        if labels is not None:
            self.set_labels(labels)
        if self._compile and stage == "fit":
            self.net.compile()

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Store the label map in the checkpoint.

        Args:
            checkpoint: The checkpoint dictionary being saved.
        """
        if self.labels is not None:
            checkpoint["labels"] = self.labels

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Restore the label map from the checkpoint.

        Args:
            checkpoint: The checkpoint dictionary being loaded.
        """
        if checkpoint.get("labels") is not None:
            self.set_labels(checkpoint["labels"])

    def on_train_start(self) -> None:
        """Reset validation metrics so sanity-check results are not retained."""
        self.val_loss.reset()
        self.val_acc.reset()
        self.val_acc_world.reset()
        self.val_acc_best.reset()

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        """Perform a single training step.

        Args:
            batch: Images, labels and villages.
            batch_idx: Index of the current batch.

        Returns:
            Loss tensor for backpropagation.
        """
        x, y, _ = batch
        logits = self.forward(x)
        loss = self.criterion(logits, y)
        self.train_loss(loss)
        self.train_acc(logits.argmax(dim=1), y)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        """Perform a single validation step.

        Args:
            batch: Images, labels and villages.
            batch_idx: Index of the current batch.
        """
        x, y, world = batch
        logits = self.forward(x)
        self.val_loss(self.criterion(logits, y))
        self.val_acc(logits.argmax(dim=1), y)
        self.val_acc_world(self.restrict(logits, world).argmax(dim=1), y)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc_world", self.val_acc_world, on_step=False, on_epoch=True)

    def on_validation_epoch_end(self) -> None:
        """Update and log the best validation accuracy seen so far."""
        self.val_acc_best(self.val_acc.compute())
        self.log("val/acc_best", self.val_acc_best.compute(), sync_dist=True, prog_bar=True)

    def on_test_epoch_start(self) -> None:
        """Start collecting test predictions."""
        self._test = {"y": [], "top": [], "prob": [], "raw": []}
        self._hardest = []

    def test_step(self, batch: Batch, batch_idx: int) -> None:
        """Collect the top-3 predictions of a test batch, restricted to each card's village.

        Args:
            batch: Images, labels and villages.
            batch_idx: Index of the current batch.
        """
        x, y, world = batch
        logits = self.forward(x).float()
        prob = self.restrict(logits, world).softmax(dim=1)
        top_p, top = prob.topk(3, dim=1)
        self._test["y"].append(y.cpu())
        self._test["top"].append(top.cpu())
        self._test["prob"].append(top_p.cpu())
        self._test["raw"].append(logits.argmax(dim=1).cpu())
        # Keep the wrong cards, then those with the lowest probability on their true unit, for
        # the review sheet.
        p_true = prob.gather(1, y.unsqueeze(1)).squeeze(1).tolist()
        right = (top[:, 0] == y).tolist()
        images = (x.float().clamp(0, 1) * 255).byte().cpu()
        offset = batch_idx * (getattr(self.trainer.test_dataloaders, "batch_size", None) or 1)
        self._hardest.extend((right[i], p, offset + i, images[i]) for i, p in enumerate(p_true))
        self._hardest = sorted(self._hardest, key=lambda h: h[:2])[: self.review_limit]

    def on_test_epoch_end(self) -> None:
        """Log top-1 and top-3 accuracy and write the report and review sheet."""
        y = torch.cat(self._test["y"])
        top = torch.cat(self._test["top"])
        prob = torch.cat(self._test["prob"])
        raw = torch.cat(self._test["raw"])
        top1 = (top[:, 0] == y).float().mean().item()
        top3 = (top == y.unsqueeze(1)).any(dim=1).float().mean().item()
        self.log("test/acc", top1)
        self.log("test/top3", top3)
        self.log("test/acc_any_world", (raw == y).float().mean().item())
        report = self._report(y, top, prob, top1, top3)
        out = Path(self.trainer.default_root_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "card_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        if self._hardest:
            self._review(out / "card_review.png", y, top, prob)

    def _name(self, index: int) -> str:
        if self.labels is None:
            return str(index)
        c = self.labels["classes"][index]
        return f"{c['en']} ({c['world']})"

    def _card_ids(self) -> list[str] | None:
        loaders = self.trainer.test_dataloaders
        items = getattr(getattr(loaders, "dataset", None), "items", None)
        return [item[3] for item in items] if items else None

    def _report(
        self, y: torch.Tensor, top: torch.Tensor, prob: torch.Tensor, top1: float, top3: float
    ) -> dict[str, Any]:
        per_unit = []
        for cls in sorted(set(y.tolist())):
            sel = y == cls
            per_unit.append({
                "unit": self._name(cls),
                "cards": int(sel.sum()),
                "top1": round((top[sel, 0] == cls).float().mean().item(), 4),
                "top3": round((top[sel] == cls).any(dim=1).float().mean().item(), 4),
            })
        confusions = Counter(
            (self._name(t), self._name(p))
            for t, p in zip(y.tolist(), top[:, 0].tolist(), strict=True)
            if t != p
        )
        ids = self._card_ids()
        wrong = [
            {
                "card": ids[i] if ids else i,
                "true": self._name(int(y[i])),
                "top3": [
                    [self._name(int(c)), round(float(p), 4)]
                    for c, p in zip(top[i], prob[i], strict=True)
                ],
            }
            for i in (top[:, 0] != y).nonzero().flatten().tolist()
        ]
        return {
            "cards": len(y),
            "top1": round(top1, 4),
            "top3": round(top3, 4),
            "per_unit": per_unit,
            "confusions": [
                {"true": t, "pred": p, "count": n} for (t, p), n in confusions.most_common()
            ],
            "wrong": wrong,
        }

    def _review(self, path: Path, y: torch.Tensor, top: torch.Tensor, prob: torch.Tensor) -> None:
        """Draw the cards with the lowest probability on their true unit, wrong ones first."""
        ids = self._card_ids()
        h, w = self._hardest[0][3].shape[1:]
        tile_w, cols = w + 280, 3
        rows = (len(self._hardest) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile_w, rows * (h + 8)), (20, 20, 24))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(14)
        for n, (right, p_true, i, img) in enumerate(self._hardest):
            x, y0 = (n % cols) * tile_w, (n // cols) * (h + 8)
            sheet.paste(Image.fromarray(img.permute(1, 2, 0).numpy(), "RGB"), (x, y0))
            lines = [
                str(ids[i] if ids else i)[-30:],
                f"true: {self._name(int(y[i]))} {p_true:.2f}",
                *(
                    f"{k + 1}. {self._name(int(c))} {float(p):.2f}"
                    for k, (c, p) in enumerate(zip(top[i], prob[i], strict=True))
                ),
            ]
            for k, line in enumerate(lines):
                colour = "white" if k != 1 else (120, 230, 120) if right else (255, 110, 110)
                draw.text((x + w + 6, y0 + 4 + k * 18), line, fill=colour, font=font)
        sheet.save(path)

    def predict_step(
        self, batch: Batch | torch.Tensor, batch_idx: int, dataloader_idx: int = 0
    ) -> dict[str, torch.Tensor]:
        """Predict a batch, restricted to each card's village when the batch carries it.

        Args:
            batch: Images alone, or images, labels and villages.
            batch_idx: Index of the current batch.
            dataloader_idx: Index of the current dataloader.

        Returns:
            Dictionary with `"logits"`, `"probs"` and `"preds"` tensors.
        """
        if isinstance(batch, torch.Tensor):
            logits = self.forward(batch)
        else:
            logits = self.restrict(self.forward(batch[0]), batch[2])
        probs = logits.float().softmax(dim=1)
        return {"logits": logits, "probs": probs, "preds": probs.argmax(dim=1)}

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Configure the optimizer and optional learning-rate scheduler.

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
