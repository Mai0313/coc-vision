"""Label real screens with a detector checkpoint, for training: confident building detections become labelled boxes, and uncertain detections, unit pictures and fixed screen regions become boxes no prediction is charged for.

The labels are written to one folder in the format of `eval/*/labels.json`: `labels.json` with every screen's `file` relative to the data folder, and `train.txt` and `val.txt` listing the screens of each part. No screen is copied. A screen found anywhere under the eval folder, by name or by content, is refused.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
import hashlib
from pathlib import Path

from PIL import Image
import hydra
import numpy as np
import torch

from coc_vision.utils import RankedLogger, setup_project_root
from coc_vision.data.components.eval_guard import refuse_eval
from coc_vision.data.components.card_datasets import to_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from omegaconf import DictConfig

    from coc_vision.models.detect_module import DetectLitModule

_PROJECT_ROOT = setup_project_root(__file__)
_CONFIG_DIR = str(_PROJECT_ROOT / "configs")

log = RankedLogger(__name__, rank_zero_only=True)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exam_screens(paths: Sequence[Path], eval_dir: Path) -> list[Path]:
    """Return the screens among `paths` that are also under `eval_dir`, by file name or by content.

    Args:
        paths: The screens to check.
        eval_dir: The folder holding the test set.

    Returns:
        The screens found among the test screens.
    """
    exams = [p for p in eval_dir.rglob("*") if p.is_file()]
    names = {p.name for p in exams}
    # Only files of the same size can hold the same bytes, so only those are read.
    sizes = {p.stat().st_size for p in paths} & {p.stat().st_size for p in exams}
    digests = {_digest(p) for p in exams if p.stat().st_size in sizes}
    return [
        p
        for p in paths
        if p.name in names or (p.stat().st_size in sizes and _digest(p) in digests)
    ]


def _inside(x: float, y: float, regions: Sequence[Sequence[float]]) -> bool:
    return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in regions)


@torch.inference_mode()
def label_screens(  # noqa: PLR0913, PLR0917
    model: DetectLitModule,
    paths: Sequence[Path],
    image_size: Sequence[int],
    keep_score: float,
    ignore_score: float,
    ignore_regions: Sequence[Sequence[float]],
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Detect on day village screens and turn the detections into labels.

    A building detection scoring at least `keep_score` becomes a labelled box. Any other detection whose final score or centre score reaches `ignore_score`, a unit picture among them, becomes a box with no class, which no prediction is charged for and no training teaches either way: a building found where it stands but not told apart from its neighbours scores low only for its class. Each of `ignore_regions` becomes such a box too, and a detection centred in one is left out.

    Args:
        model: The detector, with its label map.
        paths: The screens.
        image_size: The network's input `(height, width)`.
        keep_score: Least final score of a labelled box.
        ignore_score: Least final or centre score of a box with no class.
        ignore_regions: `(x1, y1, x2, y2)` regions of every screen, in its pixels, nobody is charged for.
        batch_size: Screens per forward pass.

    Returns:
        One entry per screen in the format of `eval/*/labels.json`, each box with its `score`.
    """
    if model.labels is None:
        msg = "The checkpoint carries no label map."
        raise ValueError(msg)
    classes = model.labels["classes"]
    device = next(model.parameters()).device
    screens = []
    for start in range(0, len(paths), batch_size):
        chunk = paths[start : start + batch_size]
        images, metas = [], []
        for p in chunk:
            with Image.open(p) as im:
                metas.append({"id": p.stem, "size": im.size, "path": str(p)})
                images.append(to_tensor(im, image_size))
        batch = (
            torch.stack(images).to(device),
            [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}]
            * len(chunk),
            torch.zeros(len(chunk), dtype=torch.long, device=device),
            metas,
        )
        decoded = model(batch[0])
        frames = model._frames_of(decoded, batch)  # noqa: SLF001
        for p, f, centres in zip(chunk, frames, decoded[1].float().cpu(), strict=True):
            boxes = []
            for box, label, score, centre in zip(
                f.boxes.tolist(),
                f.labels.tolist(),
                f.scores.tolist(),
                centres[centres > 0].tolist(),
                strict=True,
            ):
                if max(score, centre) < ignore_score or _inside(
                    (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, ignore_regions
                ):
                    continue
                c = classes[label]
                entry = {"box": [round(v, 1) for v in box], "score": round(score, 4)}
                if score >= keep_score and c.get("kind") == "building":
                    entry.update(
                        unit=c["class_id"], key=c["key"], style="{}x{}".format(*c["footprint"])
                    )
                else:
                    entry.update(unit=None, key=None, style="ignore")
                boxes.append(entry)
            boxes += [
                {"box": [float(v) for v in r], "unit": None, "key": None, "style": "ignore"}
                for r in ignore_regions
            ]
            screens.append({"file": p.name, "screen": "village", "world": "day", "boxes": boxes})
        log.info(f"Labelled {min(start + batch_size, len(paths))} of {len(paths)} screens.")
    return screens


def write_split(
    screens: Sequence[dict[str, Any]], out_dir: Path, val_count: int, seed: int
) -> dict[str, int]:
    """Write the labelled screens to `out_dir/labels.json`, with `val_count` of them picked at random for `val.txt` and the rest in `train.txt`.

    Args:
        screens: The screens' entries, each `file` relative to the data folder.
        out_dir: The folder to write into.
        val_count: Screens kept apart for validation.
        seed: Seed of the pick.

    Returns:
        The number of screens in each part.
    """
    order = np.random.default_rng(seed).permutation(len(screens)).tolist()
    parts = {
        "val": [screens[i] for i in sorted(order[:val_count])],
        "train": [screens[i] for i in sorted(order[val_count:])],
    }
    out_dir.mkdir(parents=True)
    (out_dir / "labels.json").write_text(
        json.dumps({"screens": list(screens)}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    for part, entries in parts.items():
        (out_dir / f"{part}.txt").write_text(
            "".join(f"{s['file']}\n" for s in entries), encoding="utf-8", newline="\n"
        )
    return {part: len(entries) for part, entries in parts.items()}


def pseudo_label(cfg: DictConfig) -> dict[str, Any]:
    """Label the screens `cfg.frames` matches with `cfg.ckpt_path` and write the labels to `cfg.out_dir`.

    Args:
        cfg: A DictConfig configuration composed by Hydra.

    Returns:
        The record written to `pseudo.json`.

    Raises:
        ValueError: If no screen matches, a screen lies outside `cfg.paths.coc_data_dir`, under `cfg.eval_dir`, or is also a test screen.
        FileExistsError: If `cfg.out_dir` exists.
    """
    pattern = Path(cfg.frames)
    paths = sorted(pattern.parent.glob(pattern.name))
    if not paths:
        msg = f"No screen matches {cfg.frames}."
        raise ValueError(msg)
    refuse_eval(cfg.eval_dir, paths)
    if found := exam_screens(paths, Path(cfg.eval_dir)):
        msg = f"{len(found)} screens are test screens and are never trained on: {[p.name for p in found]}"
        raise ValueError(msg)
    root = Path(cfg.paths.coc_data_dir).resolve()
    if outside := [p for p in paths if not p.resolve().is_relative_to(root)]:
        msg = f"{len(outside)} screens lie outside {root}: {[str(p) for p in outside[:3]]}"
        raise ValueError(msg)
    out = Path(cfg.out_dir)
    if out.exists():
        msg = f"{out} exists; label into a new folder."
        raise FileExistsError(msg)

    data = hydra.utils.instantiate(cfg.data)
    model: DetectLitModule = hydra.utils.instantiate(cfg.model)
    checkpoint = torch.load(cfg.ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.on_load_checkpoint(checkpoint)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")

    screens = label_screens(
        model,
        paths,
        data.image_size,
        keep_score=float(cfg.keep_score),
        ignore_score=float(cfg.ignore_score),
        ignore_regions=[list(r) for r in cfg.ignore_regions],
        batch_size=int(cfg.batch_size),
    )
    for s, p in zip(screens, paths, strict=True):
        s["file"] = p.resolve().relative_to(root).as_posix()
    counts = write_split(screens, out, int(cfg.val_count), int(cfg.seed))
    record = {
        "ckpt_path": str(cfg.ckpt_path),
        "frames": str(cfg.frames),
        "keep_score": float(cfg.keep_score),
        "ignore_score": float(cfg.ignore_score),
        "ignore_regions": [list(r) for r in cfg.ignore_regions],
        "seed": int(cfg.seed),
        "screens": counts,
        "labelled_boxes": sum(b["unit"] is not None for s in screens for b in s["boxes"]),
        "ignored_boxes": sum(b["unit"] is None for s in screens for b in s["boxes"]),
    }
    (out / "pseudo.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    log.info(f"Wrote {counts} screens to {out}: {record['labelled_boxes']} labelled boxes.")
    return record


@hydra.main(config_path=_CONFIG_DIR, config_name="pseudo_label.yaml")
def main(cfg: DictConfig) -> None:
    """Label real screens with a checkpoint.

    Args:
        cfg: A DictConfig configuration composed by Hydra.
    """
    pseudo_label(cfg)


if __name__ == "__main__":
    main()
