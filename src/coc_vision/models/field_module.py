"""LightningModule for training and evaluating `FieldNet` segmentation."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812
from lightning import LightningModule
from torchmetrics import MeanMetric

from coc_vision.models.components.gpu_augment import degrade_and_jitter_batch
from coc_vision.models.components.field_geometry import (
    SCREEN_H,
    SCREEN_W,
    FIELD_CHANNELS,
    NIGHT_FIELD_CHANNELS,
    FieldLattice,
    fit_lattice_from_mask,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from lightning.pytorch.utilities.types import OptimizerLRScheduler

    from coc_vision.models.components.field_net import FieldNet

FieldBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _epoch_metrics_state() -> dict[str, Any]:
    return {
        "inter": [0.0, 0.0, 0.0],
        "union": [0.0, 0.0, 0.0],
        "valid_px": [0.0, 0.0, 0.0],
        "lat_total": 0,
        "corner_errs": [],
        "period_errs": [],
    }


class FieldLitModule(LightningModule):
    """Train, validate, test, and predict deployable-field and wall segmentation masks.

    Args:
        net: The `FieldNet` segmentation backbone and decoder.
        image_size: Network input `(height, width)`.
        out_stride: Output mask stride relative to `image_size`.
        channel_weights: Per-channel loss weights `(playable, no_deploy, wall)`.
        boundary_weight: Extra BCE weight on 1-pixel mask boundaries.
        dice_weight: Multiplier for the soft Dice loss term.
        lr: Peak AdamW learning rate.
        weight_decay: AdamW weight decay.
        warmup_epochs: Linear warmup epochs before cosine decay.
        ema_decay: Exponential moving average decay (`0.0` disables EMA).
        gpu_augment: Whether to apply GPU degradation, flip, and affine augmentations during fit.
        hflip_prob: Probability of lockstep horizontal flip per training sample.
        affine_prob: Probability of mild scale/shift affine augmentation per training sample.
        world: The village whose ground the first output represents.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        net: FieldNet,
        image_size: Sequence[int] = (576, 1024),
        out_stride: int = 4,
        channel_weights: Sequence[float] = (1.0, 1.5, 1.5),
        boundary_weight: float = 2.0,
        dice_weight: float = 1.0,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        warmup_epochs: int = 2,
        ema_decay: float = 0.999,
        gpu_augment: bool = True,
        hflip_prob: float = 0.5,
        affine_prob: float = 0.5,
        world: str = "day",
    ) -> None:
        image_size = (int(image_size[0]), int(image_size[1]))
        channel_weights = (
            float(channel_weights[0]),
            float(channel_weights[1]),
            float(channel_weights[2]),
        )
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net"])
        self.net = net
        if world not in {"day", "night"}:
            raise ValueError(f"Unknown field world: {world}")
        self.world = world
        self.channels = NIGHT_FIELD_CHANNELS if world == "night" else FIELD_CHANNELS
        self._image_size = image_size
        self._out_stride = int(out_stride)
        self._channel_weights = channel_weights
        self.boundary_weight = float(boundary_weight)
        self.dice_weight = float(dice_weight)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.warmup_epochs = int(warmup_epochs)
        self.ema_decay = float(ema_decay)
        self.gpu_augment = bool(gpu_augment)
        self.hflip_prob = float(hflip_prob)
        self.affine_prob = float(affine_prob)

        self.__dict__["_ema"] = None
        self.__dict__["_ema_updates"] = 0
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self._val_state = _epoch_metrics_state()
        self._test_state = _epoch_metrics_state()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run `net` on a batch of `[0, 1]` RGB images."""
        return self.net(x)

    def _eval_net(self) -> FieldNet:
        ema: FieldNet | None = self.__dict__.get("_ema")
        return ema if ema is not None else self.net

    def setup(self, stage: str) -> None:
        """Initialize EMA weights when entering `fit`."""
        if self.ema_decay > 0.0 and stage == "fit":
            ema = copy.deepcopy(self.net).eval()
            ema.requires_grad_(False)
            self.__dict__["_ema"] = ema

    def on_fit_start(self) -> None:
        """Move EMA copy to device and restore online weights if resuming."""
        if self.ema_decay > 0.0:
            ema: FieldNet | None = self.__dict__.get("_ema")
            if ema is None:
                ema = copy.deepcopy(self.net).eval()
            ema = ema.to(self.device)
            ema.requires_grad_(False)
            ema.load_state_dict(self.net.state_dict())
            self.__dict__["_ema"] = ema
            if (online := self.__dict__.pop("_restored_online_state", None)) is not None:
                self.net.load_state_dict(online)
                self.__dict__["_ema_updates"] = int(self.__dict__.pop("_restored_ema_updates", 0))
            else:
                self.__dict__["_ema_updates"] = 0

    def _update_ema(self) -> None:
        ema: FieldNet | None = self.__dict__.get("_ema")
        if ema is None:
            return
        steps = int(self.__dict__.get("_ema_updates", 0)) + 1
        self.__dict__["_ema_updates"] = steps
        decay = min(self.ema_decay, (1.0 + steps) / (10.0 + steps))
        with torch.no_grad():
            for ep, sp in zip(ema.parameters(), self.net.parameters(), strict=True):
                ep.mul_(decay).add_(sp.detach().to(dtype=ep.dtype), alpha=1.0 - decay)
            for eb, sb in zip(ema.buffers(), self.net.buffers(), strict=True):
                if eb.is_floating_point():
                    eb.mul_(decay).add_(sb.detach().to(dtype=eb.dtype), alpha=1.0 - decay)
                else:
                    eb.copy_(sb)

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:  # noqa: ANN401
        """Update EMA weights after each optimizer step."""
        self._update_ema()

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Store EMA state (when present) and field metadata in checkpoints."""
        if (ema := self.__dict__.get("_ema")) is not None and "state_dict" in checkpoint:
            checkpoint["ema_online_state_dict"] = {
                k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()
            }
            checkpoint["ema_updates"] = int(self.__dict__.get("_ema_updates", 0))
            for k, v in ema.state_dict().items():
                checkpoint["state_dict"][f"net.{k}"] = v.detach().cpu().clone()
        checkpoint["labels"] = {
            "task": "field",
            "channels": list(self.channels),
            "image_size": list(self._image_size),
            "out_stride": int(self._out_stride),
        }
        if self.world == "night":
            checkpoint["labels"].update(world="night", inner_tiles=34)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Restore EMA online state metadata when loading a checkpoint."""
        if checkpoint.get("labels", {}).get("world", "day") != self.world:
            raise ValueError("Field checkpoint and configured world differ.")
        self.__dict__["_ema"] = None
        if "ema_online_state_dict" in checkpoint:
            self.__dict__["_restored_online_state"] = checkpoint["ema_online_state_dict"]
            self.__dict__["_restored_ema_updates"] = int(checkpoint.get("ema_updates", 0))

    @torch.no_grad()
    def _augment_batch(self, batch: FieldBatch) -> FieldBatch:
        images, targets, valid_masks, lattice_gt = batch
        images = degrade_and_jitter_batch(images)
        b = images.shape[0]
        if b == 0:
            return images, targets, valid_masks, lattice_gt

        dev = images.device
        if self.hflip_prob > 0.0:
            flip = torch.rand(b, device=dev) < self.hflip_prob
            if flip.any():
                images = images.clone()
                targets = targets.clone()
                valid_masks = valid_masks.clone()
                images[flip] = images[flip].flip(-1)
                targets[flip] = targets[flip].flip(-1)
                valid_masks[flip] = valid_masks[flip].flip(-1)

        if self.affine_prob > 0.0:
            apply_aff = torch.rand(b, device=dev) < self.affine_prob
            if apply_aff.any():
                theta = torch.zeros((b, 2, 3), dtype=torch.float32, device=dev)
                theta[:, 0, 0] = 1.0
                theta[:, 1, 1] = 1.0
                n_aff = int(apply_aff.sum().item())
                inv_scale = 1.0 / torch.empty(n_aff, device=dev).uniform_(0.90, 1.10)
                tx = torch.empty(n_aff, device=dev).uniform_(-0.04, 0.04)
                ty = torch.empty(n_aff, device=dev).uniform_(-0.04, 0.04)
                theta[apply_aff, 0, 0] = inv_scale
                theta[apply_aff, 1, 1] = inv_scale
                theta[apply_aff, 0, 2] = tx
                theta[apply_aff, 1, 2] = ty

                with torch.amp.autocast(dev.type, enabled=False):
                    img_grid = F.affine_grid(theta, list(images.shape), align_corners=False)
                    images = F.grid_sample(
                        images.float(),
                        img_grid,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=False,
                    ).clamp_(0.0, 1.0)
                    mask_grid = F.affine_grid(theta, list(targets.shape), align_corners=False)
                    targets = F.grid_sample(
                        targets.float(),
                        mask_grid,
                        mode="nearest",
                        padding_mode="zeros",
                        align_corners=False,
                    )
                    valid_masks = F.grid_sample(
                        valid_masks.float(),
                        mask_grid,
                        mode="nearest",
                        padding_mode="zeros",
                        align_corners=False,
                    )

        return images, targets, valid_masks, lattice_gt

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:  # noqa: ANN401
        """Apply GPU capture degradation, flip, and affine augmentations during training."""
        if self._trainer is not None and self.trainer.training and self.gpu_augment:
            return self._augment_batch(batch)
        return batch

    def _compute_loss(
        self, logits: torch.Tensor, targets: torch.Tensor, valid_masks: torch.Tensor
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        valid_f = (valid_masks > 0.5).float()

        boundary = F.max_pool2d(targets_f, 3, stride=1, padding=1) - (
            -F.max_pool2d(-targets_f, 3, stride=1, padding=1)
        )
        pix_weight = 1.0 + (self.boundary_weight - 1.0) * boundary
        bce_map = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        bce_map = bce_map * pix_weight
        probs = torch.sigmoid(logits_f)

        channel_losses: list[torch.Tensor] = []
        for ch in range(logits_f.shape[1]):
            v = valid_f[:, ch]
            v_sum = v.sum()
            if float(v_sum.item()) <= 0.0:
                continue
            bce_c = (bce_map[:, ch] * v).sum() / v_sum
            p_c = probs[:, ch] * v
            t_c = targets_f[:, ch] * v
            inter = (p_c * t_c).sum()
            union = p_c.sum() + t_c.sum()
            dice_c = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)
            channel_losses.append((bce_c + self.dice_weight * dice_c) * self._channel_weights[ch])

        if not channel_losses:
            return logits_f.sum() * 0.0
        return torch.stack(channel_losses).mean()

    def training_step(self, batch: FieldBatch, batch_idx: int) -> torch.Tensor:
        """Compute masked boundary-weighted BCE + Dice loss for one training batch."""
        images, targets, valid_masks, _ = batch
        logits = self.net(images)
        loss = self._compute_loss(logits, targets, valid_masks)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    @torch.no_grad()
    def _accumulate_eval(
        self,
        state: dict[str, Any],
        probs: torch.Tensor,
        targets: torch.Tensor,
        valid_masks: torch.Tensor,
        lattice_gt: torch.Tensor,
    ) -> None:
        pred_bin = probs >= 0.5
        tgt_bin = targets >= 0.5
        valid_bin = valid_masks > 0.5
        for ch in range(3):
            v = valid_bin[:, ch]
            v_cnt = float(v.sum().item())
            if v_cnt <= 0.0:
                continue
            state["valid_px"][ch] += v_cnt
            state["inter"][ch] += float((pred_bin[:, ch] & tgt_bin[:, ch] & v).sum().item())
            state["union"][ch] += float(((pred_bin[:, ch] | tgt_bin[:, ch]) & v).sum().item())

        for idx in range(lattice_gt.shape[0]):
            if float(lattice_gt[idx, 0].item()) <= 0.5:
                continue
            state["lat_total"] += 1
            playable_prob = probs[idx, 0].detach().float().cpu().numpy()
            fitted, _ = fit_lattice_from_mask(
                playable_prob, screen_hw=(SCREEN_H, SCREEN_W), threshold=0.5
            )
            if fitted is not None:
                gt_lat = FieldLattice(
                    float(lattice_gt[idx, 1].item()),
                    float(lattice_gt[idx, 2].item()),
                    float(lattice_gt[idx, 3].item()),
                )
                errs = fitted.corner_errors(gt_lat)
                state["corner_errs"].append(float(errs["mean"]))
                state["period_errs"].append(float(errs["period_err"]))

    def _log_eval_epoch(self, prefix: str, state: dict[str, Any]) -> None:
        valid_ious: list[float] = []
        for ch, name in enumerate(self.channels):
            if state["valid_px"][ch] > 0.0:
                union = state["union"][ch]
                iou = state["inter"][ch] / union if union > 0.0 else 1.0
                valid_ious.append(iou)
                self.log(f"{prefix}/{name}_iou", iou, prog_bar=(ch == 0))
        if valid_ious:
            mean_iou = sum(valid_ious) / len(valid_ious)
            self.log(f"{prefix}/mean_iou", mean_iou, prog_bar=True)

        lat_total = int(state["lat_total"])
        if lat_total > 0:
            corner_errs: list[float] = state["corner_errs"]
            period_errs: list[float] = state["period_errs"]
            self.log(f"{prefix}/fit_success_rate", len(corner_errs) / lat_total)
            if corner_errs:
                self.log(f"{prefix}/corner_err_px_median", float(np.median(corner_errs)))
                self.log(f"{prefix}/corner_err_px_p90", float(np.percentile(corner_errs, 90)))
                self.log(f"{prefix}/period_err_px_median", float(np.median(period_errs)))

    def on_validation_epoch_start(self) -> None:
        """Reset validation epoch accumulators."""
        self._val_state = _epoch_metrics_state()

    def validation_step(self, batch: FieldBatch, batch_idx: int) -> None:
        """Evaluate one validation batch and accumulate IoU and lattice metrics."""
        images, targets, valid_masks, lattice_gt = batch
        logits = self._eval_net()(images)
        loss = self._compute_loss(logits, targets, valid_masks)
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self._accumulate_eval(
            self._val_state, torch.sigmoid(logits), targets, valid_masks, lattice_gt
        )

    def on_validation_epoch_end(self) -> None:
        """Log epoch-aggregated validation IoU and lattice fitting metrics."""
        self._log_eval_epoch("val", self._val_state)

    def on_test_epoch_start(self) -> None:
        """Reset test epoch accumulators."""
        self._test_state = _epoch_metrics_state()

    def test_step(self, batch: FieldBatch, batch_idx: int) -> None:
        """Evaluate one test batch and accumulate IoU and lattice metrics."""
        images, targets, valid_masks, lattice_gt = batch
        logits = self._eval_net()(images)
        loss = self._compute_loss(logits, targets, valid_masks)
        self.test_loss(loss)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True)
        self._accumulate_eval(
            self._test_state, torch.sigmoid(logits), targets, valid_masks, lattice_gt
        )

    def on_test_epoch_end(self) -> None:
        """Log epoch-aggregated test IoU and lattice fitting metrics."""
        self._log_eval_epoch("test", self._test_state)

    def predict_step(
        self, batch: FieldBatch, batch_idx: int, dataloader_idx: int = 0
    ) -> torch.Tensor:
        """Return sigmoid field probabilities `(B, 3, H//s, W//s)` for a batch."""
        images = batch[0]
        return torch.sigmoid(self._eval_net()(images))

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Configure AdamW with linear warmup and cosine decay."""
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        max_epochs = int(self.trainer.max_epochs or 1) if self._trainer is not None else 1
        warmup = max(0, self.warmup_epochs)
        total = max(1, max_epochs)

        def lr_lambda(epoch: int) -> float:
            if warmup > 0 and epoch < warmup:
                return float(epoch + 1) / float(warmup)
            if total <= warmup:
                return 1.0
            progress = float(epoch - warmup) / float(total - warmup)
            return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1},
        }
