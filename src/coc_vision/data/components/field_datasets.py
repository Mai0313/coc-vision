"""Dataset classes for Clash of Clans deployable-field and wall segmentation."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from pathlib import Path

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset

from coc_vision.data.components.eval_guard import refuse_eval, refuse_night_exams
from coc_vision.models.components.field_geometry import decode_field_mask
from coc_vision.data.components.unit_icon_datasets import to_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

FieldSample = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})


def resolve_field_image_path(
    image_rel: str,
    labels_dir: Path,
    image_root: str,
    coc_data_dir: Path | None,
) -> Path:
    """Resolve a record's image path relative to `labels_dir` first, then `coc_data_dir`.

    Args:
        image_rel: Relative image path stored in `labels.json`.
        labels_dir: Directory containing `labels.json`.
        image_root: `image_root` field from `labels.json`.
        coc_data_dir: Optional fallback CoC data root directory.

    Returns:
        Resolved path to the image file.
    """
    local_path = labels_dir / image_root / image_rel
    if local_path.exists() or coc_data_dir is None:
        return local_path
    return coc_data_dir / image_root / image_rel


def _parse_lattice(lattice: dict[str, Any] | None) -> torch.Tensor:
    if not isinstance(lattice, dict):
        return torch.zeros(4, dtype=torch.float32)
    return torch.tensor(
        [
            1.0,
            float(lattice["period"]),
            float(lattice["u0"]),
            float(lattice["v0"]),
        ],
        dtype=torch.float32,
    )


class FieldDataset(Dataset[FieldSample]):
    """Segmentation dataset reading unified `labels.json` records for field masks and lattices.

    Args:
        labels_path: Path to `labels.json`.
        coc_data_dir: Fallback root directory when `image_root / image` does not exist next to `labels_path`.
        image_size: Network input `(height, width)`.
        out_stride: Output mask stride relative to `image_size`.
        split_file: Optional text file listing record `id`s to include (one per line).
        eval_dir: Optional test directory guarded against accidental inclusion.

    Raises:
        KeyError: If `split_file` lists record `id`s missing from `labels_path`.
        ValueError: If `labels_path` or any resolved image or mask lies inside `eval_dir`.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        labels_path: str | Path,
        coc_data_dir: str | Path | None = None,
        image_size: Sequence[int] = (576, 1024),
        out_stride: int = 4,
        split_file: str | Path | None = None,
        eval_dir: str | Path | None = None,
    ) -> None:
        self.labels_path = Path(labels_path)
        self.labels_dir = self.labels_path.parent
        self.coc_data_dir = Path(coc_data_dir) if coc_data_dir is not None else None
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.out_stride = int(out_stride)
        self.mask_size = (
            self.image_size[0] // self.out_stride,
            self.image_size[1] // self.out_stride,
        )

        payload = json.loads(self.labels_path.read_text(encoding="utf-8"))
        image_root = str(payload.get("image_root", "."))
        mask_root = str(payload.get("mask_root", "masks"))
        records: list[dict[str, Any]] = list(payload.get("records", ()))

        if split_file is not None:
            split_path = Path(split_file)
            wanted = [
                line.strip()
                for line in split_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            by_id = {str(rec["id"]): rec for rec in records}
            missing = [rid for rid in wanted if rid not in by_id]
            if missing:
                msg = f"{split_path} names record ids not in {self.labels_path}: {missing[:3]}"
                raise KeyError(msg)
            records = [by_id[rid] for rid in wanted]

        self.image_paths: list[Path] = []
        self.mask_paths: list[Path | None] = []
        self.lattices: list[torch.Tensor] = []
        for rec in records:
            img_path = resolve_field_image_path(
                str(rec["image"]),
                self.labels_dir,
                image_root,
                self.coc_data_dir,
            )
            mask_rel = rec.get("mask")
            mask_path = (self.labels_dir / mask_root / str(mask_rel)) if mask_rel else None
            self.image_paths.append(img_path)
            self.mask_paths.append(mask_path)
            self.lattices.append(_parse_lattice(rec.get("lattice")))

        refuse_night_exams(eval_dir, self.image_paths)
        refuse_eval(
            eval_dir,
            [
                self.labels_path,
                *self.image_paths,
                *[m for m in self.mask_paths if m is not None],
            ],
        )

    def __len__(self) -> int:
        """Return the number of records in this dataset."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> FieldSample:
        """Load one `(image, targets, valid_masks, lattice_gt)` sample."""
        img_path = self.image_paths[index]
        mask_path = self.mask_paths[index]
        lattice_gt = self.lattices[index]

        with Image.open(img_path) as im:
            image = to_tensor(im, self.image_size)

        mh, mw = self.mask_size
        if mask_path is not None and mask_path.is_file():
            with Image.open(mask_path) as mm:
                mask_rgb = mm if mm.mode == "RGB" else mm.convert("RGB")
                if mask_rgb.size != (mw, mh):
                    mask_rgb = mask_rgb.resize((mw, mh), Image.Resampling.NEAREST)
                mask_arr = np.asarray(mask_rgb, dtype=np.uint8)
            targets_np, valid_np = decode_field_mask(mask_arr)
            targets = torch.from_numpy(targets_np)
            valid_masks = torch.from_numpy(valid_np)
        else:
            targets = torch.zeros((3, mh, mw), dtype=torch.float32)
            valid_masks = torch.zeros((3, mh, mw), dtype=torch.float32)

        return image, targets, valid_masks, lattice_gt


class FieldImageFolder(Dataset[FieldSample]):
    """Unlabelled folder of images returning dummy targets and lattices for prediction.

    Args:
        folder: Directory containing image files.
        image_size: Network input `(height, width)`.
        out_stride: Output mask stride relative to `image_size`.
    """

    def __init__(
        self,
        folder: str | Path,
        image_size: Sequence[int] = (576, 1024),
        out_stride: int = 4,
    ) -> None:
        self.folder = Path(folder)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.out_stride = int(out_stride)
        self.mask_size = (
            self.image_size[0] // self.out_stride,
            self.image_size[1] // self.out_stride,
        )
        self.image_paths = sorted(
            p
            for p in self.folder.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
        )

    def __len__(self) -> int:
        """Return the number of images in this folder."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> FieldSample:
        """Load one unlabelled image with zeroed target and lattice placeholders."""
        with Image.open(self.image_paths[index]) as im:
            image = to_tensor(im, self.image_size)
        mh, mw = self.mask_size
        targets = torch.zeros((3, mh, mw), dtype=torch.float32)
        valid_masks = torch.zeros((3, mh, mw), dtype=torch.float32)
        lattice_gt = torch.zeros(4, dtype=torch.float32)
        return image, targets, valid_masks, lattice_gt
