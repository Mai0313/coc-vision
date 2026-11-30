"""Labelled screens read from folders, for training that reads only files: synthetic sets written by `synthesize` and real screens labelled by `pseudo_label`."""

from __future__ import annotations

import os
import sys
import json
import ctypes
from typing import TYPE_CHECKING, Any
from pathlib import Path

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2

from coc_vision.data.components.synth import degrade
from coc_vision.data.components.card_datasets import WORLDS, to_tensor
from coc_vision.data.components.unit_icon_datasets import _target

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from coc_vision.data.components.unit_icon_datasets import Sample

_BELOW_NORMAL_PRIORITY_CLASS = 0x4000
# Least share of a box the crop has to keep for the box to stay labelled; a box cut further is one nobody is charged for.
_MIN_KEPT = 0.5


def lower_priority(_worker_id: int = 0) -> None:
    """Run the calling process below normal priority; a `worker_init_fn` for loader workers."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        # The handle is pointer-sized; returned as ctypes' default int it is cut to 32 bits and rejected.
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(kernel32.GetCurrentProcess())
        kernel32.SetPriorityClass(handle, _BELOW_NORMAL_PRIORITY_CLASS)
    else:
        os.nice(10)


class ScreenFiles(Dataset["Sample"]):
    """Every screen a folder's `labels.json` lists, in the format of `exams/*/labels.json`.

    A box names its class by `key` in the label map, or else by its screen's `world` and its `unit` (a unit's English name or a building's class id). A box with neither (`unit` null) is one no prediction is charged for and no training teaches either way, label -1. Boxes are in the pixels of the file they belong to, whatever its size.

    Args:
        folder: Directory holding `labels.json` and `frames/`.
        classes: The label map's classes, in order.
        image_size: Output `(height, width)`.
        augment: Whether to degrade (blur, noise, compression) and colour-jitter each screen.
        zoom: Largest zoom of a random crop, which keeps the screen's shape; 1 crops nothing.
        scope: The classes the labels cover (`units` or `buildings`), or `None` for both; scoring charges a screen only for those.

    Raises:
        KeyError: If a box names a key the label map lacks.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        folder: str | Path,
        classes: Sequence[dict[str, Any]],
        image_size: Sequence[int],
        augment: bool = False,
        zoom: float = 1.0,
        scope: str | None = None,
    ) -> None:
        self.root = Path(folder)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.augment = augment
        self.zoom = float(zoom)
        self.scope = scope
        by_key = {c["key"]: i for i, c in enumerate(classes)}
        by_name = {(c["world"], c.get("class_id") or c["en"]): i for i, c in enumerate(classes)}
        listing = json.loads((self.root / "labels.json").read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = []
        for screen in listing["screens"]:
            labels = []
            for b in screen["boxes"]:
                if b.get("key") is not None:
                    if b["key"] not in by_key:
                        msg = f"{self.root}: {b['key']} is not in the label map."
                        raise KeyError(msg)
                    labels.append(by_key[b["key"]])
                else:
                    labels.append(by_name.get((screen["world"], b["unit"]), -1))
            self.items.append({
                "path": self.root / "frames" / screen["file"],
                "boxes": np.asarray([b["box"] for b in screen["boxes"]], np.float32).reshape(-1, 4),
                "labels": np.asarray(labels, np.int64),
                "world": screen["world"],
                "screen": screen["screen"],
                "styles": [b["style"] for b in screen["boxes"]],
            })
        self._rng: np.random.Generator | None = None
        self._jitter = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.25)

    def __len__(self) -> int:
        """Return the number of screens."""
        return len(self.items)

    def _crop(
        self, image: Image.Image, boxes: np.ndarray, labels: np.ndarray, rng: np.random.Generator
    ) -> tuple[Image.Image, np.ndarray, np.ndarray]:
        """Cut a random window of the screen's shape, zoomed in by up to `zoom`, and move the boxes with it."""
        scale = rng.uniform(1.0, self.zoom)
        w, h = image.size
        cw, ch = w / scale, h / scale
        left, top = rng.uniform(0, w - cw), rng.uniform(0, h - ch)
        image = image.crop((round(left), round(top), round(left + cw), round(top + ch)))
        image = image.resize((w, h), Image.Resampling.BILINEAR)
        moved = (boxes - [left, top, left, top]) * scale
        clipped = np.clip(moved, 0, [w, h, w, h])
        area = np.prod(moved[:, 2:] - moved[:, :2], axis=1)
        kept = np.prod(np.clip(clipped[:, 2:] - clipped[:, :2], 0, None), axis=1)
        share = kept / np.maximum(area, 1e-6)
        labels = np.where(share >= _MIN_KEPT, labels, -1)
        inside = kept > 0
        return image, clipped[inside], labels[inside]

    def __getitem__(self, index: int) -> Sample:
        """Load screen `index`.

        Args:
            index: Screen index.

        Returns:
            `(image, target, world, meta)`, world being 0 for day and 1 for night.
        """
        item = self.items[index]
        boxes, labels = item["boxes"], item["labels"]
        with Image.open(item["path"]) as im:
            image = im.convert("RGB")
        size = image.size
        if self.augment:
            if self._rng is None:
                self._rng = np.random.default_rng(torch.initial_seed())
            rng = self._rng
            if self.zoom > 1:
                image, boxes, labels = self._crop(image, boxes, labels, rng)
            small = image.resize((self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR)
            tensor = to_tensor(degrade(small, rng), self.image_size)
            torch.manual_seed(int(rng.integers(2**31)))
            tensor = self._jitter(tensor)
        else:
            tensor = to_tensor(image, self.image_size)
        meta = {
            "id": item["path"].stem,
            "size": size,
            "path": str(item["path"]),
            "screen": item["screen"],
            "styles": item["styles"],
            "scope": self.scope or "",
        }
        return tensor, _target(boxes, labels, size), WORLDS.index(item["world"]), meta


class MixedBatches(Sampler[list[int]]):
    """Batches of a concatenation of two datasets, a fixed number from the second in each.

    An epoch goes once through the first dataset in random order, dropping the last incomplete batch. The second is drawn in random order too, starting over whenever it runs out, so each of its items comes up about equally often.

    Args:
        first: Length of the first dataset, whose indices come first.
        second: Length of the second dataset, whose indices follow the first's.
        batch_size: Items per batch.
        second_share: Share of each batch from the second dataset, rounded to whole items.
    """

    def __init__(self, first: int, second: int, batch_size: int, second_share: float) -> None:
        self.first = first
        self.second = second
        self.per_second = round(batch_size * second_share) if second else 0
        self.per_first = batch_size - self.per_second
        if self.per_first <= 0:
            msg = f"A share of {second_share} leaves no room for the first dataset."
            raise ValueError(msg)

    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        return self.first // self.per_first

    def __iter__(self) -> Iterator[list[int]]:
        """Yield the batches of one epoch."""
        generator = torch.Generator()
        generator.manual_seed(int(torch.randint(2**62, ()).item()))
        order = torch.randperm(self.first, generator=generator).tolist()
        pool: list[int] = []
        for k in range(len(self)):
            batch = order[k * self.per_first : (k + 1) * self.per_first]
            for _ in range(self.per_second):
                if not pool:
                    pool = (torch.randperm(self.second, generator=generator) + self.first).tolist()
                batch.append(pool.pop())
            yield batch
