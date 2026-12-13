"""Label real screens with a detector checkpoint, for training: confident building detections become labelled boxes, and uncertain detections, unit pictures and fixed screen regions become boxes no prediction is charged for. When `army` is set, the battle card row is matched to the folder's `army.json` or `armies.json` and labelled with its unit classes instead of being ignored.

The labels are written to one folder in the format of `eval/*/labels.json`: `labels.json` with every screen's `file` relative to the data folder, and `train.txt` and `val.txt` listing the screens of each part. No screen is copied. A screen found anywhere under the eval folder, by name or by content, is refused.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from pathlib import Path

from PIL import Image
import hydra
import numpy as np
import torch

from coc_vision.utils import RankedLogger, setup_project_root
from coc_vision.data.components.eval_guard import refuse_eval, exam_screens
from coc_vision.data.components.screen_synth import BAND_TOP
from coc_vision.data.components.unit_icon_datasets import WORLDS, to_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from omegaconf import DictConfig

    from coc_vision.models.detect_module import DetectLitModule
    from coc_vision.models.components.box_metrics import Frame

_PROJECT_ROOT = setup_project_root(__file__)
_CONFIG_DIR = str(_PROJECT_ROOT / "configs")

_CARD_MIN_CENTRE = 0.5
_EDGE_MARGIN = 8.0

log = RankedLogger(__name__, rank_zero_only=True)


def _inside(x: float, y: float, regions: Sequence[Sequence[float]]) -> bool:
    return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in regions)


def _army_units(spec: dict[str, Any], heroes: Sequence[str] = ()) -> list[str]:
    """Return the unit names in one army record, in card-row order."""
    siege = [spec["siege"]] if spec.get("siege") else []
    return [*spec.get("units", ()), *siege, *spec.get("heroes", heroes), *spec.get("spells", ())]


def load_armies(paths: Sequence[Path]) -> list[list[str]]:
    """Read the expected card-row unit names for each screen from `armies.json` or `army.json` beside it.

    Args:
        paths: The screens to resolve armies for.

    Returns:
        One list of English unit names per screen, in `paths` order.

    Raises:
        FileNotFoundError: If a screen's folder holds neither `armies.json` nor `army.json`.
        KeyError: If `armies.json` does not match the screen's file stem uniquely.
    """
    cache: dict[Path, tuple[str, dict[str, Any]]] = {}
    resolved: list[list[str]] = []
    for p in paths:
        folder = p.parent
        if folder not in cache:
            armies_path, army_path = folder / "armies.json", folder / "army.json"
            if armies_path.is_file():
                cache[folder] = ("armies", json.loads(armies_path.read_text(encoding="utf-8")))
            elif army_path.is_file():
                cache[folder] = ("army", json.loads(army_path.read_text(encoding="utf-8")))
            else:
                msg = f"No army.json or armies.json in {folder}."
                raise FileNotFoundError(msg)
        kind, meta = cache[folder]
        if kind == "army":
            resolved.append(_army_units(meta))
            continue
        armies_map = meta["armies"]
        tokens = set(p.stem.split("-"))
        matches = [k for k in armies_map if k in tokens]
        if len(matches) != 1:
            msg = f"Cannot match {p.name} to one army in {folder / 'armies.json'}: {matches}"
            raise KeyError(msg)
        resolved.append(_army_units(armies_map[matches[0]], meta.get("heroes", ())))
    return resolved


def _match_cards(
    f: Frame,
    centres: Sequence[float],
    raw_logits: torch.Tensor,
    unit_indices: list[int],
    army_units: Sequence[int],
) -> dict[int, int]:
    """Match non-edge card-row detections strongest-first to `army_units` by their top day-unit logit."""
    if not unit_indices or not army_units or not len(f.boxes):
        return {}
    width = f.size[0]
    box_list = f.boxes.tolist()
    top_pos = raw_logits[:, torch.tensor(unit_indices, dtype=torch.long)].argmax(dim=1).tolist()
    candidates = [
        j
        for j, box in enumerate(box_list)
        if (box[1] + box[3]) / 2 >= BAND_TOP
        and centres[j] >= _CARD_MIN_CENTRE
        and box[0] > _EDGE_MARGIN
        and box[2] < width - _EDGE_MARGIN
    ]
    candidates.sort(key=lambda j: centres[j], reverse=True)
    remaining = list(army_units)
    matched: dict[int, int] = {}
    for j in candidates:
        cls_idx = unit_indices[top_pos[j]]
        if cls_idx in remaining:
            remaining.remove(cls_idx)
            matched[j] = cls_idx
    return matched


def _screen_boxes(  # noqa: PLR0913, PLR0917
    f: Frame,
    centres: list[float],
    raw_logits: torch.Tensor,
    classes: Sequence[dict[str, Any]],
    keep_score: float,
    ignore_score: float,
    ignore_regions: Sequence[Sequence[float]],
    unit_indices: list[int],
    army_units: list[int] | None,
) -> list[dict[str, Any]]:
    """Turn one screen's decoded detections into labelled and ignored boxes."""
    regions = (
        [r for r in ignore_regions if r[1] < BAND_TOP]
        if army_units is not None
        else ignore_regions
    )
    card_matches = (
        _match_cards(f, centres, raw_logits, unit_indices, army_units)
        if army_units is not None
        else {}
    )
    boxes = []
    for j, (box, label, score, centre) in enumerate(
        zip(f.boxes.tolist(), f.labels.tolist(), f.scores.tolist(), centres, strict=True)
    ):
        if j in card_matches:
            c = classes[card_matches[j]]
            boxes.append({
                "box": [round(v, 1) for v in box],
                "score": round(centre, 4),
                "unit": c["en"],
                "key": c["key"],
                "style": "battle",
            })
            continue
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if max(score, centre) < ignore_score or _inside(cx, cy, regions):
            continue
        c = classes[label]
        entry: dict[str, Any] = {"box": [round(v, 1) for v in box], "score": round(score, 4)}
        if (
            score >= keep_score
            and c.get("kind") in {"building", "bubble"}
            and (army_units is None or cy < BAND_TOP)
        ):
            style = "{}x{}".format(*c["footprint"]) if c.get("kind") == "building" else "bubble"
            entry.update(unit=c.get("class_id", c["en"]), key=c["key"], style=style)
        else:
            entry.update(unit=None, key=None, style="ignore")
        boxes.append(entry)
    boxes += [
        {"box": [float(v) for v in r], "unit": None, "key": None, "style": "ignore"}
        for r in regions
    ]
    return boxes


def _screen_worlds(paths: Sequence[Path]) -> list[str]:
    """Read the village recorded for each opening. Legacy scout folders contain only day frames."""
    villages: dict[Path, dict[str, str]] = {}
    for folder in {p.parent for p in paths}:
        tsv = folder / "worlds.tsv"
        if tsv.is_file():
            villages[folder] = dict(
                row.split("\t")
                for row in tsv.read_text(encoding="utf-8").splitlines()
                if row.strip()
            )
    return [villages.get(p.parent, {}).get(p.stem, "day") for p in paths]


@torch.inference_mode()
def label_screens(  # noqa: PLR0913, PLR0917
    model: DetectLitModule,
    paths: Sequence[Path],
    image_size: Sequence[int],
    keep_score: float,
    ignore_score: float,
    ignore_regions: Sequence[Sequence[float]],
    batch_size: int = 8,
    armies: Sequence[Sequence[str] | None] | None = None,
) -> list[dict[str, Any]]:
    """Detect on village screens and turn the detections into labels for the recorded world.

    A building or bubble detection scoring at least `keep_score` becomes a labelled box. Any other detection whose final score or centre score reaches `ignore_score`, a unit picture among them, becomes a box with no class, which no prediction is charged for and no training teaches either way: a building found where it stands but not told apart from its neighbours scores low only for its class. Each of `ignore_regions` becomes such a box too, and a detection centred in one is left out. When `armies` is given for a screen, card-row `ignore_regions` are omitted and non-edge card detections matching the screen's known army become labelled unit boxes.

    Args:
        model: The detector, with its label map.
        paths: The screens.
        image_size: The network's input `(height, width)`.
        keep_score: Least final score of a labelled box.
        ignore_score: Least final or centre score of a box with no class.
        ignore_regions: `(x1, y1, x2, y2)` regions of every screen, in its pixels, nobody is charged for.
        batch_size: Screens per forward pass.
        armies: Optional per-screen list of expected English unit names on the battle card row.

    Returns:
        One entry per screen in the format of `eval/*/labels.json`, each box with its `score`.

    Raises:
        ValueError: If the model has no label map or `armies` length differs from `paths`.
        KeyError: If `armies` names an unknown day unit.
    """
    if model.labels is None:
        msg = "The checkpoint carries no label map."
        raise ValueError(msg)
    if armies is not None and len(armies) != len(paths):
        msg = f"Expected {len(paths)} army entries, got {len(armies)}."
        raise ValueError(msg)
    classes = model.labels["classes"]
    worlds = _screen_worlds(paths)
    if "night" in worlds:
        if not any(c["world"] == "night" and c.get("kind") == "building" for c in classes):
            raise ValueError("The checkpoint cannot label builder base buildings.")
        if armies is not None:
            raise ValueError("Army manifests are only supported on home village scouts.")
    day_units = {
        c["en"]: i
        for i, c in enumerate(classes)
        if c["world"] == "day" and c.get("kind") not in {"building", "bubble"}
    }
    unit_indices = list(day_units.values())
    army_indices: list[list[int] | None] | None = None
    if armies is not None:
        army_indices = [
            [day_units[u] for u in army] if army is not None else None for army in armies
        ]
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
            torch.tensor(
                [WORLDS.index(w) for w in worlds[start : start + len(chunk)]], device=device
            ),
            metas,
        )
        decoded = model(batch[0])
        frames = model._frames_of(decoded, batch)  # noqa: SLF001
        for bi, (p, f, centres_row, logits_row) in enumerate(
            zip(chunk, frames, decoded[1].float().cpu(), decoded[2].float().cpu(), strict=True)
        ):
            keep = centres_row > 0
            boxes = _screen_boxes(
                f,
                centres_row[keep].tolist(),
                logits_row[keep],
                classes,
                keep_score,
                ignore_score,
                ignore_regions,
                unit_indices,
                army_indices[start + bi] if army_indices is not None else None,
            )
            screens.append({
                "file": p.name,
                "screen": "village",
                "world": worlds[start + bi],
                "boxes": boxes,
            })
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
    root = Path(cfg.paths.coc_data_dir).resolve()
    if pattern.suffix == ".txt" and pattern.is_file():
        paths = [root / row for row in pattern.read_text(encoding="utf-8").splitlines() if row]
    else:
        paths = sorted(pattern.parent.glob(pattern.name))
    if not paths:
        msg = f"No screen matches {cfg.frames}."
        raise ValueError(msg)
    refuse_eval(cfg.eval_dir, paths)
    if found := exam_screens(paths, Path(cfg.eval_dir)):
        msg = f"{len(found)} screens are test screens and are never trained on: {[p.name for p in found]}"
        raise ValueError(msg)
    if outside := [p for p in paths if not p.resolve().is_relative_to(root)]:
        msg = f"{len(outside)} screens lie outside {root}: {[str(p) for p in outside[:3]]}"
        raise ValueError(msg)
    out = Path(cfg.out_dir)
    if out.exists():
        msg = f"{out} exists; label into a new folder."
        raise FileExistsError(msg)
    use_army = bool(cfg.get("army", False))
    worlds = _screen_worlds(paths)
    if "night" in worlds:
        if use_army:
            raise ValueError("Army manifests are only supported on home village scouts.")
        if 0 < int(cfg.val_count) < len(paths):
            raise ValueError(
                "Keep both stages together. Label one frozen split at a time with val_count=0 or the full count."
            )
    armies = load_armies(paths) if use_army else None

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
        armies=armies,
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
        "army": use_army,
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
