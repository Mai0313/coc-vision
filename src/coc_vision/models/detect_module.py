from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any
from pathlib import Path
import functools
import dataclasses

from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F  # noqa: N812
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchvision.ops import complete_box_iou_loss, generalized_box_iou_loss

from coc_vision.models.components.box_metrics import Frame, score_frames
from coc_vision.models.components.gpu_augment import degrade_and_jitter_batch

if TYPE_CHECKING:
    from collections.abc import Callable

    from lightning.pytorch.utilities.types import OptimizerLRScheduler

    from coc_vision.models.components.detect_net import Maps, DetectNet

Batch = tuple[torch.Tensor, list[dict[str, torch.Tensor]], torch.Tensor, list[dict[str, Any]]]
WORLDS = ("day", "night")
# Review sheet colours by outcome.
_COLOURS = {
    "right": (80, 230, 80),
    "wrong": (255, 70, 70),
    "false": (255, 170, 30),
    "edge": (90, 170, 255),
    "ignored": (160, 160, 160),
    "missed": (255, 60, 255),
}


class DetectLitModule(LightningModule):
    """Train and score a `DetectNet`, with each detection's class restricted to the screen's village.

    Training places a Gaussian peak on every box's centre cell for the centre heatmap (focal loss) and teaches the box and the class on the cells around it, weighted by that peak; a box labelled -1 teaches nothing and its cells are not taught that nothing is there either. The label map rides in every checkpoint, together with a description of the network's outputs, so export can write it beside the ONNX model. Testing scores the detections against the labelled boxes (average precision at IoU 0.5 and counts of what was found, missed and made up), each screen only against the classes its labels cover (units or buildings), and building screens a second time by building type with the levels ignored, writes `detect_report.json` and draws `detect_review.png`, the labelled screens with the most mistakes first. Prediction writes every screen with its detections drawn on it under `predictions/` and the detections as `detections.json`.

    Args:
        net: The detector.
        optimizer: Partial that builds an optimizer given `params`.
        scheduler: Optional partial that builds an LR scheduler given `optimizer`.
        num_classes: Number of classes.
        score_threshold: Least score (centre score times class probability) of a detection that counts.
        iou_threshold: Least overlap for a detection to find a labelled box.
        label_smoothing: Label smoothing of the class loss.
        box_weight: Weight of the box loss against the heatmap and class losses.
        type_loss_weight: Share of the class loss given to the building-type marginal cross-entropy; `0.0` keeps flat per-class cross-entropy only.
        min_sigma_scale: Minimum Gaussian sigma as a multiple of network stride (`8` px).
        quality_focal: Whether to weight positive heatmap peaks by detached predicted box IoU (`0.5 + 0.5 * IoU`).
        ciou_loss: Whether to use Complete IoU loss instead of Generalized IoU loss for box regression.
        ema_decay: Exponential moving average decay for evaluation weights (`0.0` disables EMA).
        review_limit: Most screens on the review sheet.
        compile: Whether to compile `net` with `torch.compile` during fit setup.
        init_weights: A checkpoint of this module whose weights training starts from, or `None`; nothing else of it is taken, so the schedule starts over.
        anneal_epochs: Final epochs in which load-time image augmentation is disabled (`0` keeps augmentation on throughout).
        teacher_net: Optional `DetectNet` architecture used as a frozen soft-distillation teacher.
        teacher_ckpt: Optional checkpoint path whose `net.*` weights populate `teacher_net`.
        distill_weight: Multiplier on the soft distillation loss (`0.0` disables distillation).
        distill_temp: Softmax temperature for active-cell class-logit KL distillation.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        net: DetectNet,
        optimizer: Callable[..., torch.optim.Optimizer],
        scheduler: Callable[..., torch.optim.lr_scheduler.LRScheduler] | None,
        num_classes: int,
        score_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        label_smoothing: float = 0.1,
        box_weight: float = 2.0,
        type_loss_weight: float = 0.0,
        min_sigma_scale: float = 0.5,
        quality_focal: bool = False,
        ciou_loss: bool = False,
        ema_decay: float = 0.0,
        review_limit: int = 30,
        compile: bool = False,  # noqa: A002
        init_weights: str | None = None,
        anneal_epochs: int = 0,
        teacher_net: DetectNet | None = None,
        teacher_ckpt: str | None = None,
        distill_weight: float = 0.0,
        distill_temp: float = 2.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            logger=False, ignore=["net", "teacher_net", "optimizer", "scheduler"]
        )
        self.net = net
        self.__dict__["_teacher"] = teacher_net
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
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.label_smoothing = label_smoothing
        self.box_weight = box_weight
        self.type_loss_weight = type_loss_weight
        self.min_sigma_scale = min_sigma_scale
        self.quality_focal = quality_focal
        self.ciou_loss = ciou_loss
        self.ema_decay = ema_decay
        self.review_limit = review_limit
        self.anneal_epochs = int(anneal_epochs)
        self.teacher_ckpt = teacher_ckpt
        self.distill_weight = float(distill_weight)
        self.distill_temp = float(distill_temp)
        self.__dict__["_ema"] = None
        self.__dict__["_ema_updates"] = 0
        self.labels: dict[str, Any] | None = None
        self.register_buffer(
            "class_world", torch.zeros(num_classes, dtype=torch.long), persistent=False
        )
        self.class_building = [False] * num_classes
        self.class_bubble = [False] * num_classes
        self.class_type = list(range(num_classes))
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_map_best = MaxMetric()
        self._frames: list[Frame] = []
        self._predictions: list[dict[str, Any]] = []
        if init_weights:
            checkpoint = torch.load(init_weights, map_location="cpu", weights_only=True)
            self.load_state_dict(checkpoint["state_dict"])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detect objects in a batch of `[0, 1]` RGB images.

        Args:
            x: A `(batch, 3, height, width)` tensor.

        Returns:
            `boxes`, `scores` and `class_logits` as `DetectNet.decode` describes them.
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
        self.class_building = [c.get("kind") == "building" for c in classes]
        self.class_bubble = [c.get("kind") == "bubble" for c in classes]
        # A building's type is its name whatever the level; a unit or bubble is its own type.
        types: dict[str, int] = {}
        self.class_type = [
            types.setdefault(f"building/{c['world']}/{c['name']}" if b else c["key"], len(types))
            for c, b in zip(classes, self.class_building, strict=True)
        ]

    def restrict(self, logits: torch.Tensor, world: torch.Tensor) -> torch.Tensor:
        """Mask the class logits of the other village.

        Args:
            logits: A `(batch, k, num_classes)` tensor.
            world: A `(batch,)` tensor, 0 for day and 1 for night.

        Returns:
            The logits with the other village's classes at negative infinity.
        """
        if self.labels is None:
            return logits
        other = self.class_world.view(1, 1, -1) != world.view(-1, 1, 1)
        return logits.masked_fill(other, float("-inf"))

    def setup(self, stage: str) -> None:
        """Take the label map from the datamodule and prepare EMA, optional teacher, or compile.

        Args:
            stage: Lightning stage (`"fit"`, `"validate"`, `"test"`, or `"predict"`).

        Raises:
            ValueError: If distillation is enabled with `teacher_ckpt` while `teacher_net` is missing.
        """
        datamodule = getattr(self.trainer, "datamodule", None) if self._trainer else None
        labels = getattr(datamodule, "labels", None)
        if labels is not None:
            self.set_labels(labels)
        if self.ema_decay > 0.0 and stage == "fit":
            ema = copy.deepcopy(self.net).eval()
            ema.requires_grad_(False)
            self.__dict__["_ema"] = ema
        if stage == "fit" and self.distill_weight > 0.0 and self.teacher_ckpt:
            teacher: DetectNet | None = self.__dict__.get("_teacher")
            if teacher is None:
                msg = "teacher_net must be provided when teacher_ckpt and distill_weight > 0 are set."
                raise ValueError(msg)
            ckpt = torch.load(self.teacher_ckpt, map_location="cpu", weights_only=True)
            raw_state = ckpt.get("state_dict", ckpt)
            net_keys = {
                k.removeprefix("net."): v for k, v in raw_state.items() if k.startswith("net.")
            }
            teacher.load_state_dict(net_keys or raw_state, strict=True)
            teacher.eval()
            teacher.requires_grad_(False)
        if self._compile and stage == "fit":
            # Training and validation call `maps` and `decode` directly, past the module's `__call__`.
            self.net.maps = torch.compile(self.net.maps)

    def on_fit_start(self) -> None:
        """Initialize EMA and optional frozen teacher weights at the start of training."""
        if self.ema_decay > 0.0:
            ema: DetectNet | None = self.__dict__.get("_ema")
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
        if (teacher := self.__dict__.get("_teacher")) is not None and self.distill_weight > 0.0:
            teacher = teacher.to(self.device).eval()
            teacher.requires_grad_(False)
            self.__dict__["_teacher"] = teacher

    def on_train_epoch_start(self) -> None:
        """Disable load-time image augmentation for the final `anneal_epochs` epochs."""
        if self.anneal_epochs <= 0 or not self._trainer:
            return
        max_epochs = int(self.trainer.max_epochs or 0)
        datamodule = getattr(self.trainer, "datamodule", None)
        if max_epochs > 0 and hasattr(datamodule, "set_augment"):
            datamodule.set_augment(self.trainer.current_epoch < max_epochs - self.anneal_epochs)

    def _update_ema(self) -> None:
        ema: DetectNet | None = self.__dict__.get("_ema")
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
        """Update EMA parameters after each optimizer step."""
        self._update_ema()

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Store the label map, with a description of the network's outputs, in the checkpoint.

        Args:
            checkpoint: The checkpoint dictionary being saved.
        """
        if (ema := self.__dict__.get("_ema")) is not None and "state_dict" in checkpoint:
            checkpoint["ema_online_state_dict"] = {
                k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()
            }
            checkpoint["ema_updates"] = int(self.__dict__.get("_ema_updates", 0))
            for k, v in ema.state_dict().items():
                checkpoint["state_dict"][f"net.{k}"] = v.detach().cpu().clone()
        if self.labels is not None:
            checkpoint["labels"] = {
                **self.labels,
                "output": {
                    "boxes": "(batch, k, 4) x1, y1, x2, y2 as fractions of the input's width and height",
                    "scores": "(batch, k) centre score in [0, 1], descending; rows under min_score or overlapping a stronger box by more than nms_iou are all zero",
                    "class_logits": "(batch, k, classes) logits in the order of `classes`",
                    "max_detections": self.net.max_detections,
                    "min_score": self.net.min_score,
                    "nms_iou": self.net.nms_iou,
                    "score_threshold": self.score_threshold,
                },
            }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Restore the label map from the checkpoint and clear any prior EMA weights.

        Args:
            checkpoint: The checkpoint dictionary being loaded.
        """
        self.__dict__["_ema"] = None
        if checkpoint.get("labels") is not None:
            labels = {k: v for k, v in checkpoint["labels"].items() if k != "output"}
            self.set_labels(labels)
        if "ema_online_state_dict" in checkpoint:
            self.__dict__["_restored_online_state"] = checkpoint["ema_online_state_dict"]
            self.__dict__["_restored_ema_updates"] = int(checkpoint.get("ema_updates", 0))

    def _cls_loss(
        self, cls_logits_pos: torch.Tensor, cls_targets_pos: torch.Tensor, wgt: torch.Tensor
    ) -> torch.Tensor:
        loss_cls = (
            F.cross_entropy(
                cls_logits_pos,
                cls_targets_pos,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
            * wgt
        ).sum() / wgt.sum()
        if self.type_loss_weight <= 0:
            return loss_cls
        type_index = torch.tensor(self.class_type, dtype=torch.long, device=cls_logits_pos.device)
        same_type = type_index[cls_targets_pos].unsqueeze(1) == type_index.unsqueeze(0)
        log_type_p = cls_logits_pos.masked_fill(~same_type, float("-inf")).logsumexp(
            -1
        ) - cls_logits_pos.logsumexp(-1)
        loss_type = (-log_type_p * wgt).sum() / wgt.sum()
        return (1.0 - self.type_loss_weight) * loss_cls + self.type_loss_weight * loss_type

    def _heat_loss(  # noqa: PLR0913, PLR0917
        self,
        heat_logits: torch.Tensor,
        box: torch.Tensor,
        heat_t: torch.Tensor,
        box_t: torch.Tensor,
        ignore: torch.Tensor,
        xs: torch.Tensor,
        ys: torch.Tensor,
    ) -> torch.Tensor:
        p = heat_logits[:, 0].sigmoid().clamp(1e-4, 1 - 1e-4)
        pos = heat_t == 1
        neg = ~pos & ~ignore
        neg_term = (torch.log(1 - p) * p**2 * (1 - heat_t) ** 4)[neg].sum()
        if self.quality_focal and pos.any():
            b, _, h, w = heat_logits.shape
            gx = xs.view(1, 1, w).expand(b, h, w)[pos]
            gy = ys.view(1, h, 1).expand(b, h, w)[pos]
            sides = box.detach().permute(0, 2, 3, 1)[pos]
            pred_pos = torch.stack(
                (gx - sides[:, 0], gy - sides[:, 1], gx + sides[:, 2], gy + sides[:, 3]), dim=1
            )
            tgt_pos = box_t[pos]
            lo = torch.maximum(pred_pos[:, :2], tgt_pos[:, :2])
            hi = torch.minimum(pred_pos[:, 2:], tgt_pos[:, 2:])
            inter = (hi - lo).clamp(min=0).prod(dim=1)
            area_p = (pred_pos[:, 2:] - pred_pos[:, :2]).clamp(min=0).prod(dim=1)
            area_t = (tgt_pos[:, 2:] - tgt_pos[:, :2]).clamp(min=0).prod(dim=1)
            iou_pos = inter / (area_p + area_t - inter).clamp(min=1e-6)
            q_pos = 0.5 + 0.5 * iou_pos
            pos_term = (q_pos * (1.0 - p[pos]) * torch.log(p[pos])).sum()
        else:
            pos_term = (torch.log(p) * (1 - p) ** 2)[pos].sum()
        return -(pos_term + neg_term) / pos.sum().clamp(min=1)

    def _loss(
        self, maps: Maps, targets: list[dict[str, torch.Tensor]], height: int, width: int
    ) -> dict[str, torch.Tensor]:
        heat_logits, box, cls = (m.float() for m in maps)
        b, _, h, w = heat_logits.shape
        s = self.net.stride
        device = heat_logits.device
        ys = (torch.arange(h, device=device) + 0.5) * s
        xs = (torch.arange(w, device=device) + 0.5) * s
        heat_t = torch.zeros(b, h, w, device=device)
        weight = torch.zeros(b, h, w, device=device)
        box_t = torch.zeros(b, h, w, 4, device=device)
        cls_t = torch.zeros(b, h, w, dtype=torch.long, device=device)
        scale = torch.tensor([width, height, width, height], dtype=torch.float32, device=device)
        ignore = torch.zeros(b, h, w, dtype=torch.bool, device=device)
        for i, t in enumerate(targets):
            keep = t["labels"] >= 0
            for x1, y1, x2, y2 in (t["boxes"][~keep].to(device) * scale).tolist():
                ignore[i] |= (
                    (xs.view(1, -1) >= x1)
                    & (xs.view(1, -1) <= x2)
                    & (ys.view(-1, 1) >= y1)
                    & (ys.view(-1, 1) <= y2)
                )
            boxes = t["boxes"][keep].to(device) * scale
            labels = t["labels"][keep].to(device)
            if not len(boxes):
                continue
            cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
            sx = (
                ((boxes[:, 2] - boxes[:, 0]) / 6)
                .clamp(min=s * self.min_sigma_scale)
                .view(-1, 1, 1)
            )
            sy = (
                ((boxes[:, 3] - boxes[:, 1]) / 6)
                .clamp(min=s * self.min_sigma_scale)
                .view(-1, 1, 1)
            )
            dx = xs.view(1, 1, -1) - cx.view(-1, 1, 1)
            dy = ys.view(1, -1, 1) - cy.view(-1, 1, 1)
            g = torch.exp(-(dx**2 / (2 * sx**2) + dy**2 / (2 * sy**2)))
            ix = torch.div(cx, s, rounding_mode="floor").long().clamp(0, w - 1)
            iy = torch.div(cy, s, rounding_mode="floor").long().clamp(0, h - 1)
            g[torch.arange(len(boxes), device=device), iy, ix] = 1.0
            peak, owner = g.max(dim=0)
            heat_t[i] = peak
            weight[i] = peak * (peak > 0.5)
            box_t[i] = boxes[owner]
            cls_t[i] = labels[owner]

        loss_heat = self._heat_loss(heat_logits, box, heat_t, box_t, ignore, xs, ys)
        region = weight > 0
        if region.any():
            sides = box.permute(0, 2, 3, 1)[region]
            gx = xs.view(1, 1, w).expand(b, h, w)[region]
            gy = ys.view(1, h, 1).expand(b, h, w)[region]
            pred = torch.stack(
                (gx - sides[:, 0], gy - sides[:, 1], gx + sides[:, 2], gy + sides[:, 3]), dim=1
            )
            wgt = weight[region]
            box_loss_fn = complete_box_iou_loss if self.ciou_loss else generalized_box_iou_loss
            loss_box = (box_loss_fn(pred, box_t[region], reduction="none") * wgt).sum() / wgt.sum()
            loss_cls = self._cls_loss(cls.permute(0, 2, 3, 1)[region], cls_t[region], wgt)
        else:
            loss_box = loss_cls = (box.sum() + cls.sum()) * 0
        loss = loss_heat + self.box_weight * loss_box + loss_cls
        return {"loss": loss, "heat": loss_heat, "box": loss_box, "cls": loss_cls}

    def _distill_loss(self, s_maps: Maps, t_maps: Maps) -> torch.Tensor:
        """Compute soft heatmap and sparse active-cell class-logit KL distillation loss."""
        with torch.amp.autocast(s_maps[0].device.type, enabled=False):
            s_heat = s_maps[0].float()
            t_heat = t_maps[0].detach().float()
            t_p = t_heat.sigmoid().clamp(1e-4, 1.0 - 1e-4)
            s_p = s_heat.sigmoid()
            w_heat = (t_p - s_p).abs().square()
            loss_heat = (
                w_heat * F.binary_cross_entropy_with_logits(s_heat, t_p, reduction="none")
            ).sum() / (t_p > 0.2).float().sum().clamp(min=1.0)
            mask = t_p[:, 0] > 0.1
            if mask.any():
                s_c = s_maps[2].permute(0, 2, 3, 1)[mask].float()
                t_c = t_maps[2].detach().permute(0, 2, 3, 1)[mask].float()
                w_c = t_p[:, 0][mask]
                temp = self.distill_temp
                kl = F.kl_div(
                    F.log_softmax(s_c / temp, dim=-1),
                    F.softmax(t_c / temp, dim=-1),
                    reduction="none",
                ).sum(dim=-1) * (temp * temp)
                loss_cls = (kl * w_c).sum() / w_c.sum().clamp(min=1.0)
            else:
                loss_cls = s_maps[2].sum() * 0.0
            return loss_heat + loss_cls

    def _frames_of(self, decoded: tuple[torch.Tensor, ...], batch: Batch) -> list[Frame]:
        """Turn a batch's decoded output into scored detections in each screen's pixels."""
        boxes, scores, logits = (d.float() for d in decoded)
        _, targets, world, metas = batch
        probs = self.restrict(logits, world).softmax(dim=2)
        p, labels = probs.max(dim=2)
        frames = []
        building = torch.tensor(self.class_building, dtype=torch.bool, device=labels.device)
        bubble = torch.tensor(self.class_bubble, dtype=torch.bool, device=labels.device)
        unit = ~(building | bubble)
        building_cpu = torch.tensor(self.class_building, dtype=torch.bool)
        bubble_cpu = torch.tensor(self.class_bubble, dtype=torch.bool)
        unit_cpu = ~(building_cpu | bubble_cpu)
        scope_masks = {
            "units": (unit, unit_cpu),
            "buildings": (building, building_cpu),
            "bubbles": (bubble, bubble_cpu),
        }
        for i, meta in enumerate(metas):
            w, h = meta["size"]
            scale = torch.tensor([w, h, w, h], dtype=torch.float32)
            keep = scores[i] > 0
            gt_labels = targets[i]["labels"].cpu()
            # A screen whose labels cover only one kind is not charged for the others.
            if (masks := scope_masks.get(str(meta.get("scope", "")))) is not None:
                pred_mask, gt_mask = masks
                keep &= pred_mask[labels[i]]
                gt_labels = gt_labels.masked_fill(~gt_mask[gt_labels.clamp(min=0)], -1)
            if meta.get("target") is not None:
                # Own-village exams may label only one building type, at any level.
                target = self.class_type[int(meta["target"])]
                by_type = torch.tensor(self.class_type, device=labels.device)
                keep &= by_type[labels[i]] == target
            frames.append(
                Frame(
                    id=str(meta["id"]),
                    size=(int(w), int(h)),
                    gt_boxes=targets[i]["boxes"].float().cpu() * scale,
                    gt_labels=gt_labels,
                    boxes=boxes[i][keep].cpu() * scale,
                    labels=labels[i][keep].cpu(),
                    scores=(scores[i][keep] * p[i][keep]).cpu(),
                    path=str(meta.get("path", "")),
                    screen=str(meta.get("screen", "")),
                    gt_styles=list(meta.get("styles", [])),
                    scope=str(meta.get("scope", "")),
                )
            )
        return frames

    def on_train_start(self) -> None:
        """Reset validation metrics so sanity-check results are not retained."""
        self.val_loss.reset()
        self.val_map_best.reset()

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:  # noqa: ANN401
        """Apply GPU batch degradations and color jitter during non-annealed training epochs."""
        if self._trainer is not None and self.trainer.training:
            dm = getattr(self.trainer, "datamodule", None)
            max_epochs = int(self.trainer.max_epochs or 0)
            annealing = (
                self.anneal_epochs > 0
                and max_epochs > 0
                and self.trainer.current_epoch >= max_epochs - self.anneal_epochs
            )
            if getattr(dm, "gpu_augment", False) and not annealing:
                batch = (degrade_and_jitter_batch(batch[0]), *batch[1:])
        return batch

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        """Perform a single training step.

        Args:
            batch: Images, targets, villages and meta.
            batch_idx: Index of the current batch.

        Returns:
            Loss tensor for backpropagation.
        """
        images, targets, _, _ = batch
        s_maps = self.net.maps(images)
        losses = self._loss(s_maps, targets, *images.shape[-2:])
        if (
            (teacher := self.__dict__.get("_teacher")) is not None
            and self.distill_weight > 0.0
            and self.teacher_ckpt
        ):
            with torch.no_grad():
                t_maps = teacher.maps(images)
            loss_kd = self._distill_loss(s_maps, t_maps)
            losses["loss"] = losses["loss"] + self.distill_weight * loss_kd
            self.log("train/loss_kd", loss_kd, on_step=False, on_epoch=True)
        self.train_loss(losses["loss"])
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        for key in ("heat", "box", "cls"):
            self.log(f"train/loss_{key}", losses[key], on_step=False, on_epoch=True)
        return losses["loss"]

    def on_validation_epoch_start(self) -> None:
        """Start collecting validation detections."""
        self._frames = []

    def _eval_net(self) -> DetectNet:
        return self.__dict__.get("_ema") or self.net

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        """Compute the validation loss and collect the detections.

        Args:
            batch: Images, targets, villages and meta.
            batch_idx: Index of the current batch.
        """
        images, targets, _, _ = batch
        eval_net = self._eval_net()
        maps = eval_net.maps(images)
        self.val_loss(self._loss(maps, targets, *images.shape[-2:])["loss"])
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self._frames += self._frames_of(eval_net.decode(maps, *images.shape[-2:]), batch)

    def on_validation_epoch_end(self) -> None:
        """Log the validation mAP at IoU 0.5, its best so far, and the share of boxes found right."""
        result = score_frames(self._frames, self.iou_threshold, self.score_threshold)
        self.log("val/map50", result["map50"], prog_bar=True)
        self.log("val/right", result["right"] / max(1, result["boxes"]))
        self.log("val/false", float(result["false"]))
        for stage in ("stage_1", "stage_2"):
            frames = [f for f in self._frames if f.screen == stage]
            if frames:
                counts = score_frames(frames, self.iou_threshold, self.score_threshold)
                self.log(f"val/{stage}/right", counts["right"] / max(1, counts["boxes"]))
                self.log(f"val/{stage}/false", float(counts["false"]))
        self.val_map_best(result["map50"])
        self.log("val/map50_best", self.val_map_best.compute(), sync_dist=True, prog_bar=True)

    def on_test_epoch_start(self) -> None:
        """Start collecting test detections."""
        self._frames = []

    def test_step(self, batch: Batch, batch_idx: int) -> None:
        """Collect the detections of a test batch, restricted to each screen's village.

        Args:
            batch: Images, targets, villages and meta.
            batch_idx: Index of the current batch.
        """
        self._frames += self._frames_of(self._eval_net()(batch[0]), batch)

    def on_test_epoch_end(self) -> None:
        """Log the test scores and write the report and review sheet."""
        screens = {}
        for screen in sorted({f.screen for f in self._frames} - {""}):
            subset = [f for f in self._frames if f.screen == screen]
            part = score_frames(subset, self.iou_threshold, self.score_threshold)
            screens[screen] = {k: v for k, v in part.items() if k != "ap50"}
            if subset[0].scope == "buildings":
                screens[screen]["building_types"] = self._building_types(subset)
            self.log(f"test/{screen}/map50", part["map50"])
            self.log(f"test/{screen}/right", part["right"] / max(1, part["boxes"]))
        result = score_frames(self._frames, self.iou_threshold, self.score_threshold)
        boxes = max(1, result["boxes"])
        self.log("test/map50", result["map50"])
        self.log("test/right", result["right"] / boxes)
        self.log("test/missed", result["missed"] / boxes)
        self.log("test/false", float(result["false"]))
        out = Path(self.trainer.default_root_dir)
        out.mkdir(parents=True, exist_ok=True)
        report = {**self._report(result), "screens": screens, "styles": self._styles()}
        report["building_types"] = self._building_types()
        (out / "detect_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        self._review(out / "detect_review.png")

    def _building_types(self, subset: list[Frame] | None = None) -> dict[str, Any] | None:
        """Score the building screens again with each class replaced by its building type, so a right building at the wrong level counts as right."""
        frames = [
            f for f in (self._frames if subset is None else subset) if f.scope == "buildings"
        ]
        if not frames:
            return None
        types = torch.tensor(self.class_type)

        def by_type(labels: torch.Tensor) -> torch.Tensor:
            return torch.where(labels >= 0, types[labels.clamp(min=0)], labels)

        copies = [
            dataclasses.replace(f, gt_labels=by_type(f.gt_labels), labels=by_type(f.labels))
            for f in frames
        ]
        result = score_frames(copies, self.iou_threshold, self.score_threshold)
        if subset is None:
            self.log("test/building_type/map50", result["map50"])
            self.log("test/building_type/right", result["right"] / max(1, result["boxes"]))
        return {k: v for k, v in result.items() if k != "ap50"}

    def _name(self, index: int) -> str:
        if self.labels is None:
            return str(index)
        c = self.labels["classes"][index]
        if c.get("kind") == "building":
            a, b = c["levels"]
            return f"{c['en']} {a}" if a == b else f"{c['en']} {a}-{b}"
        if c.get("kind") == "bubble":
            if c.get("name") == "BoatNotice":
                return "Boat Notice"
            en = str(c["en"])
            return f"{en} (Full)" if c.get("full") and "full" not in en.lower() else en
        return str(c["en"])

    def _styles(self) -> dict[str, dict[str, int]]:
        """Count the outcomes of the labelled boxes by the style of their picture."""
        styles: dict[str, dict[str, int]] = {}
        for f in self._frames:
            for status, style in zip(f.gt_status, f.gt_styles, strict=False):
                if status != "ignored":
                    counts = styles.setdefault(
                        style, dict.fromkeys(("boxes", "right", "wrong", "missed"), 0)
                    )
                    counts["boxes"] += 1
                    counts[status] += 1
        return styles

    def _report(self, result: dict[str, Any]) -> dict[str, Any]:
        per_unit: dict[int, dict[str, Any]] = {}
        events: dict[str, list[dict[str, Any]]] = {
            "wrong": [],
            "missed": [],
            "false": [],
            "edge": [],
        }
        for f in self._frames:
            for j, status in enumerate(f.gt_status):
                if status == "ignored":
                    continue
                c = int(f.gt_labels[j])
                unit = per_unit.setdefault(
                    c, {"unit": self._name(c), "boxes": 0, "right": 0, "wrong": 0, "missed": 0}
                )
                unit["boxes"] += 1
                unit[status] += 1
                event = {
                    "frame": f.id,
                    "box": [round(v, 1) for v in f.gt_boxes[j].tolist()],
                    "true": self._name(c),
                    "style": f.gt_styles[j] if j < len(f.gt_styles) else "",
                }
                if status == "wrong":
                    i = f.gt_match[j]
                    events["wrong"].append({
                        **event,
                        "pred": self._name(int(f.labels[i])),
                        "score": round(float(f.scores[i]), 4),
                    })
                elif status == "missed":
                    events["missed"].append(event)
            for i, status in enumerate(f.pred_status):
                if status in {"false", "edge"}:
                    events[status].append({
                        "frame": f.id,
                        "box": [round(v, 1) for v in f.boxes[i].tolist()],
                        "pred": self._name(int(f.labels[i])),
                        "score": round(float(f.scores[i]), 4),
                    })
        for c, unit in per_unit.items():
            unit["ap50"] = round(result["ap50"].get(c, 0.0), 4)
        return {
            "frames": len(self._frames),
            "score_threshold": self.score_threshold,
            "iou_threshold": self.iou_threshold,
            **{k: v for k, v in result.items() if k != "ap50"},
            "per_unit": sorted(
                per_unit.values(), key=lambda u: (u["right"] / u["boxes"], u["unit"])
            ),
            "wrong_boxes": events["wrong"],
            "missed_boxes": events["missed"],
            "false_boxes": events["false"],
            "edge_boxes": events["edge"],
        }

    def _draw(self, image: Image.Image, f: Frame, top: int) -> None:
        """Draw a frame's outcomes on `image`, a crop of the frame starting at row `top`."""
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(13)
        shown = [(i, s) for i, s in enumerate(f.pred_status) if s != "below"]
        for k, (i, status) in enumerate(sorted(shown, key=lambda t: float(f.boxes[t[0]][0]))):
            x1, y1, x2, y2 = f.boxes[i].tolist()
            draw.rectangle((x1, y1 - top, x2, y2 - top), outline=_COLOURS[status], width=3)
            text = f"{self._name(int(f.labels[i]))} {float(f.scores[i]):.2f}"
            if status == "wrong":
                j = f.gt_match.index(i)
                text += f" (is {self._name(int(f.gt_labels[j]))})"
            draw.text((x1, y1 - top - 16 - 15 * (k % 2)), text, fill=_COLOURS[status], font=font)
        for j, status in enumerate(f.gt_status):
            if status == "missed":
                x1, y1, x2, y2 = f.gt_boxes[j].tolist()
                draw.rectangle(
                    (x1 + 4, y1 - top + 4, x2 - 4, y2 - top - 4),
                    outline=_COLOURS["missed"],
                    width=2,
                )
                draw.text(
                    (x1 + 6, y2 - top - 22),
                    f"missed: {self._name(int(f.gt_labels[j]))}",
                    fill=_COLOURS["missed"],
                    font=font,
                )

    def _review(self, path: Path) -> None:
        """Draw the labelled screens, those with the most mistakes first, cropped to their boxes."""

        def mistakes(f: Frame) -> tuple[int, float]:
            bad = sum(s in {"wrong", "missed"} for s in f.gt_status) + sum(
                s in {"false", "edge"} for s in f.pred_status
            )
            right = [float(f.scores[i]) for i, s in enumerate(f.pred_status) if s == "right"]
            return -bad, min(right, default=1.0)

        frames = [f for f in sorted(self._frames, key=mistakes) if f.path][: self.review_limit]
        tiles = []
        font = ImageFont.load_default(15)
        for f in frames:
            with Image.open(f.path) as im:
                image = im.convert("RGB")
            ys = [*f.gt_boxes[:, 1::2].flatten().tolist()] + [
                v
                for i, s in enumerate(f.pred_status)
                if s != "below"
                for v in f.boxes[i, 1::2].tolist()
            ]
            top = max(0, int(min(ys, default=0)) - 48)
            bottom = min(image.height, int(max(ys, default=image.height)) + 12)
            tile = Image.new("RGB", (image.width, bottom - top + 22), (20, 20, 24))
            tile.paste(image.crop((0, top, image.width, bottom)), (0, 22))
            self._draw(tile, f, top - 22)
            summary = "  ".join(
                f"{k} {f.gt_status.count(k) + f.pred_status.count(k)}"
                for k in ("right", "wrong", "missed", "false", "edge")
            )
            ImageDraw.Draw(tile).text((6, 3), f"{f.id}   {summary}", fill="white", font=font)
            tiles.append(tile)
        if not tiles:
            return
        sheet = Image.new(
            "RGB", (max(t.width for t in tiles), sum(t.height for t in tiles)), (20, 20, 24)
        )
        y = 0
        for tile in tiles:
            sheet.paste(tile, (0, y))
            y += tile.height
        sheet.save(path)

    def predict_step(
        self, batch: Batch, batch_idx: int, dataloader_idx: int = 0
    ) -> list[dict[str, Any]]:
        """Detect on a batch of screens, draw each with its detections and return them.

        Args:
            batch: Images, targets (unused), villages and meta.
            batch_idx: Index of the current batch.
            dataloader_idx: Index of the current dataloader.

        Returns:
            One entry per screen: its id, village, size and detections (box in the screen's pixels, class index, key, English name and score), strongest first.
        """
        out = Path(self.trainer.default_root_dir) / "predictions"
        out.mkdir(parents=True, exist_ok=True)
        results = []
        for f, world in zip(
            self._frames_of(self._eval_net()(batch[0]), batch), batch[2].tolist(), strict=True
        ):
            keep = [
                i
                for i in torch.argsort(f.scores, descending=True).tolist()
                if f.scores[i] >= self.score_threshold
            ]
            detections = [
                {
                    "box": [round(v, 1) for v in f.boxes[i].tolist()],
                    "class": int(f.labels[i]),
                    "key": self.labels["classes"][int(f.labels[i])]["key"]
                    if self.labels
                    else None,
                    "en": self._name(int(f.labels[i])),
                    "score": round(float(f.scores[i]), 4),
                }
                for i in keep
            ]
            results.append({
                "frame": f.id,
                "world": WORLDS[world],
                "size": list(f.size),
                "detections": detections,
            })
            if f.path:
                f.pred_status = ["below"] * len(f.boxes)
                for i in keep:
                    f.pred_status[i] = "right"
                f.gt_status = []
                with Image.open(f.path) as im:
                    image = im.convert("RGB")
                self._draw(image, f, 0)
                image.save(out / f"{f.id}.png")
        self._predictions += results
        return results

    def on_predict_epoch_start(self) -> None:
        """Start collecting the predictions."""
        self._predictions = []

    def on_predict_epoch_end(self) -> None:
        """Write the detections of every screen as `detections.json`."""
        name = (
            "detections.json"
            if self.trainer.world_size == 1
            else f"detections_rank{self.global_rank}.json"
        )
        path = Path(self.trainer.default_root_dir) / name
        path.write_text(
            json.dumps(self._predictions, ensure_ascii=False, indent=1), encoding="utf-8"
        )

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
