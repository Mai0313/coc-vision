"""Labelled screens read from files, for training that reads only files: synthetic sets written by `synthesize` and real screens labelled by `pseudo_label`."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from pathlib import Path

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2

from coc_vision.data.components.synth import degrade
from coc_vision.data.components.eval_guard import refuse_eval, refuse_night_exams
from coc_vision.data.components.unit_icon_datasets import WORLDS, _target, to_tensor

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from coc_vision.data.components.unit_icon_datasets import Sample

# Least share of a box the crop has to keep for the box to stay labelled; a box cut further is one nobody is charged for.
_MIN_KEPT = 0.5


class ScreenFiles(Dataset["Sample"]):
    """Every screen a `labels.json` lists, or only those a list names, in the format of `eval/*/labels.json`.

    A box names its class by `key` in the label map, or else by its screen's `world` and its `unit` (a unit's English name or a building's class id). A box with neither (`unit` null) is one no prediction is charged for and no training teaches either way, label -1. Boxes are in the pixels of the file they belong to, whatever its size.

    Args:
        labels: The `labels.json` file.
        frames: The folder each screen's `file` is relative to.
        classes: The label map's classes, in order.
        image_size: Output `(height, width)`.
        augment: Whether to degrade (blur, noise, compression) and colour-jitter each screen.
        zoom: Largest zoom of a random crop, which keeps the screen's shape; 1 crops nothing.
        scope: The classes the labels cover (`units`, `buildings`, or `bubbles`), or `None` for all; scoring charges a screen only for those.
        only: A text file naming one screen's `file` per line, or `None` for every screen `labels` lists.
        eval_dir: The test set's folder, which no screen may lie in, or `None` for no check.
        gpu_augment: Skip CPU `degrade` and `ColorJitter` so a GPU caller applies batched degradations after transfer.

    Raises:
        KeyError: If a box names a key the label map lacks, or `only` names a screen `labels` lacks.
        ValueError: If a screen lies inside `eval_dir`.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        labels: str | Path,
        frames: str | Path,
        classes: Sequence[dict[str, Any]],
        image_size: Sequence[int],
        augment: bool = False,
        zoom: float = 1.0,
        scope: str | None = None,
        only: str | Path | None = None,
        eval_dir: str | Path | None = None,
        gpu_augment: bool = False,
    ) -> None:
        self.root = Path(frames)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.augment = augment
        self.zoom = float(zoom)
        self.scope = scope
        self.gpu_augment = bool(gpu_augment)
        by_key = {c["key"]: i for i, c in enumerate(classes)}
        by_name = {(c["world"], c.get("class_id") or c["en"]): i for i, c in enumerate(classes)}
        listing = json.loads(Path(labels).read_text(encoding="utf-8"))["screens"]
        if only is not None:
            by_file = {s["file"]: s for s in listing}
            names = [n for n in Path(only).read_text(encoding="utf-8").splitlines() if n.strip()]
            if missing := [n for n in names if n not in by_file]:
                msg = f"{only} names screens {labels} does not list: {missing[:3]}"
                raise KeyError(msg)
            listing = [by_file[n] for n in names]
        # Store screen and box metadata in compact contiguous arrays instead of per-screen dicts to keep worker RAM small.
        n_screens = len(listing)
        n_boxes = sum(len(s["boxes"]) for s in listing)
        self._files: list[str] = [""] * n_screens
        self._screens: list[str] = [""] * n_screens
        self._worlds = np.zeros(n_screens, dtype=np.uint8)
        self._offsets = np.zeros(n_screens + 1, dtype=np.int32)
        self._boxes = np.zeros((n_boxes, 4), dtype=np.float32)
        self._labels = np.zeros(n_boxes, dtype=np.int16)
        self._styles: list[list[str]] | None = None if augment else []

        cursor = 0
        folders: set[Path] = set()
        for idx, screen in enumerate(listing):
            file_rel = str(screen["file"])
            self._files[idx] = file_rel
            self._screens[idx] = str(screen["screen"])
            self._worlds[idx] = WORLDS.index(screen["world"])
            folders.add((self.root / file_rel).parent)
            world_name = screen["world"]
            raw_boxes = screen["boxes"]
            end = cursor + len(raw_boxes)
            self._offsets[idx + 1] = end
            if raw_boxes:
                self._boxes[cursor:end] = np.asarray([b["box"] for b in raw_boxes], np.float32)
                box_labels = np.empty(len(raw_boxes), dtype=np.int16)
                for k, b in enumerate(raw_boxes):
                    if b.get("key") is not None:
                        if b["key"] not in by_key:
                            msg = f"{labels}: {b['key']} is not in the label map."
                            raise KeyError(msg)
                        box_labels[k] = by_key[b["key"]]
                    else:
                        box_labels[k] = by_name.get((world_name, b["unit"]), -1)
                self._labels[cursor:end] = box_labels
            if self._styles is not None:
                self._styles.append([b["style"] for b in raw_boxes])
            cursor = end
        refuse_eval(eval_dir, folders)
        refuse_night_exams(eval_dir, (self.root / p for p in self._files))
        self._augment_enabled = torch.tensor(bool(augment), dtype=torch.bool).share_memory_()
        self._rng: np.random.Generator | None = None
        self._jitter = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.25)

    @property
    def items(self) -> list[dict[str, Any]]:
        """Materialize per-screen metadata dictionaries on demand."""
        out: list[dict[str, Any]] = []
        for idx, file_rel in enumerate(self._files):
            lo, hi = int(self._offsets[idx]), int(self._offsets[idx + 1])
            out.append({
                "path": self.root / file_rel,
                "boxes": self._boxes[lo:hi],
                "labels": self._labels[lo:hi].astype(np.int64),
                "world": WORLDS[int(self._worlds[idx])],
                "screen": self._screens[idx],
                "styles": self._styles[idx] if self._styles is not None else [],
            })
        return out

    def set_augment(self, enabled: bool) -> None:
        """Toggle load-time augmentation cleanly across DataLoader worker processes."""
        self.augment = bool(enabled)
        self._augment_enabled.fill_(self.augment)

    def __len__(self) -> int:
        """Return the number of screens."""
        return len(self._files)

    def _crop(
        self,
        image: Image.Image,
        boxes: np.ndarray,
        labels: np.ndarray,
        rng: np.random.Generator,
        out_size: tuple[int, int] | None = None,
    ) -> tuple[Image.Image, np.ndarray, np.ndarray]:
        """Cut a random window of the screen's shape, zoomed in by up to `zoom`, and move the boxes with it."""
        scale = rng.uniform(1.0, self.zoom)
        w, h = image.size
        cw, ch = w / scale, h / scale
        left, top = rng.uniform(0, w - cw), rng.uniform(0, h - ch)
        image = image.crop((round(left), round(top), round(left + cw), round(top + ch)))
        image = image.resize(out_size or (w, h), Image.Resampling.BILINEAR)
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
        lo, hi = int(self._offsets[index]), int(self._offsets[index + 1])
        boxes = self._boxes[lo:hi]
        labels = self._labels[lo:hi].astype(np.int64)
        path = self.root / self._files[index]
        with Image.open(path) as im:
            image = im if im.mode == "RGB" else im.convert("RGB")
            size = image.size
            if bool(self._augment_enabled.item()):
                if self._rng is None:
                    self._rng = np.random.default_rng(torch.initial_seed())
                rng = self._rng
                if self.zoom > 1:
                    image, boxes, labels = self._crop(
                        image, boxes, labels, rng, out_size=(self.image_size[1], self.image_size[0])
                    )
                if self.gpu_augment:
                    tensor = to_tensor(image, self.image_size)
                else:
                    target_wh = (self.image_size[1], self.image_size[0])
                    small = (
                        image
                        if image.size == target_wh
                        else image.resize(target_wh, Image.Resampling.BILINEAR)
                    )
                    tensor = to_tensor(degrade(small, rng), self.image_size)
                    torch.manual_seed(int(rng.integers(2**31)))
                    tensor = self._jitter(tensor)
            else:
                tensor = to_tensor(image, self.image_size)
        meta = {
            "id": path.stem,
            "size": size,
            "path": str(path),
            "screen": self._screens[index],
            "styles": self._styles[index] if self._styles is not None else [],
            "scope": self.scope or "",
        }
        return tensor, _target(boxes, labels, size), int(self._worlds[index]), meta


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
