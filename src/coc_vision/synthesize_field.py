"""Generate synthetic village field segmentation datasets."""

from __future__ import annotations

import os
import json
import time
import signal
from typing import TYPE_CHECKING, Any
import hashlib
from pathlib import Path
import multiprocessing as mp

from PIL import Image
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from numpy.random import SeedSequence, default_rng

from coc_vision.utils import RankedLogger, setup_project_root
from coc_vision.utils.priority import lower_priority
from coc_vision.data.components.synth import CardRenderer
from coc_vision.data.components.units import load_units
from coc_vision.data.components.eval_guard import refuse_eval
from coc_vision.data.components.field_synth import (
    FieldSample,
    FieldRenderer,
    FieldSynthConfig,
    render_preview_sheet,
)
from coc_vision.data.components.village_synth import (
    VillageConfig,
    VillageRenderer,
    build_hud,
    load_bubbles,
    load_buildings,
)
from coc_vision.models.components.field_geometry import FIELD_CHANNELS, NIGHT_FIELD_CHANNELS

if TYPE_CHECKING:
    from omegaconf import DictConfig

_PROJECT_ROOT = setup_project_root(__file__)
_CONFIG_DIR = str(_PROJECT_ROOT / "configs")
log = RankedLogger(__name__, rank_zero_only=True)

_FIXED = ("seed", "image_size", "mask_size", "quality")
_renderer: FieldRenderer | None = None
_seed: int = 1


def _init_worker(renderer: FieldRenderer, seed: int) -> None:
    global _renderer, _seed  # noqa: PLW0603
    lower_priority()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    _renderer = renderer
    _seed = seed


def _draw_one(job: tuple[int, str, str, tuple[int, int], int]) -> dict[str, Any]:
    """Render one sample and atomically write its JPEG frame and PNG mask."""
    index, frames_dir, masks_dir, (height, width), quality = job
    if _renderer is None:
        msg = "Worker renderer not initialized."
        raise RuntimeError(msg)
    rng = default_rng(SeedSequence([_seed, index]))
    sample = _renderer.render(rng)

    rec_id = f"{index:06d}"
    img_name = f"{rec_id}.jpg"
    mask_name = f"{rec_id}.png"

    img_path = Path(frames_dir) / img_name
    img_tmp = img_path.with_suffix(".tmp")
    sample.image.resize((width, height), Image.Resampling.BILINEAR).save(
        img_tmp, "JPEG", quality=quality
    )
    img_tmp.replace(img_path)

    mask_path = Path(masks_dir) / mask_name
    mask_tmp = mask_path.with_suffix(".tmp")
    Image.fromarray(sample.mask, "RGB").save(mask_tmp, "PNG")
    mask_tmp.replace(mask_path)

    return {
        "id": rec_id,
        "image": f"frames/{img_name}",
        "mask": mask_name,
        "lattice": None
        if _renderer.config.world == "night"
        else {
            "period": round(sample.lattice.period, 4),
            "u0": round(sample.lattice.u0, 4),
            "v0": round(sample.lattice.v0, 4),
        },
        "has_red_line": bool(sample.has_red_line),
        "anchor": "synthetic",
        "source": "synthetic",
    }


def _file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_signatures(eval_dir: Path | None) -> tuple[set[str], set[str]]:
    """Collect filenames and SHA-256 hashes of all image files under ``eval_dir``."""
    names: set[str] = set()
    hashes: set[str] = set()
    if eval_dir is None or not eval_dir.is_dir():
        return names, hashes
    for p in eval_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            names.add(p.name)
            hashes.add(_file_sha256(p))
    return names, hashes


def _load_worlds_tsv(folder: Path) -> dict[str, str]:
    """Read optional ``worlds.tsv`` in ``folder``, keyed by file stem."""
    tsv = folder / "worlds.tsv"
    if not tsv.is_file():
        return {}
    mapping: dict[str, str] = {}
    for line in tsv.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 2 and parts[0]:
            mapping[Path(parts[0]).stem] = parts[1].strip().lower()
    return mapping


def _collect_hud_frames(
    hud_dirs: list[Path], eval_dir: Path | None = None, limit: int = 40
) -> list[Path]:
    """Collect day-only, non-eval PNG/JPG screen paths from ``hud_dirs``."""
    eval_names, eval_hashes = _eval_signatures(eval_dir)
    found: list[Path] = []
    for d in hud_dirs:
        if "20261129_scout_tests" in d.parts:
            msg = f"hud_dirs must never include 20261129_scout_tests: {d}"
            raise ValueError(msg)
        if not d.is_dir():
            continue
        worlds = _load_worlds_tsv(d)
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            if worlds.get(p.stem, "day") == "night":
                continue
            if p.name in eval_names or _file_sha256(p) in eval_hashes:
                continue
            found.append(p)
            if len(found) >= limit:
                return found
    return found


def _build_battle_cards(
    icons_dir: Path | None, seed: int, max_cards: int = 80, world: str = "day"
) -> list[Image.Image]:
    """Pre-render transparent battle card sprites from ``icons_dir`` if available."""
    if icons_dir is None or not (icons_dir / "manifest.json").is_file():
        return []
    units = [u for u in load_units(icons_dir) if u.world == world and u.icons]
    if not units:
        return []
    loaded: dict[str, Image.Image] = {}
    for u in units:
        for fname in u.icons:
            p = icons_dir / fname
            if fname not in loaded and p.is_file():
                with Image.open(p) as im:
                    loaded[fname] = im.convert("RGBA")
    if not loaded:
        return []
    card_renderer = CardRenderer(
        list(loaded.values()),
        fonts=("impact.ttf", "ariblk.ttf", "arialbd.ttf", "seguibl.ttf", "DejaVuSans-Bold.ttf"),
    )
    rng = default_rng(SeedSequence([seed, 99991]))
    cards: list[Image.Image] = []
    for _ in range(max_cards):
        u = units[int(rng.integers(len(units)))]
        icon = loaded.get(u.icons[int(rng.integers(len(u.icons)))])
        if icon is not None:
            cards.append(
                card_renderer.render(icon, u.kind, u.world, u.name, rng, background=False)
            )
    return cards


def _prepare_set_and_hud(
    out: Path, record: dict[str, Any], hud_dirs: list[Path], eval_dir: Path | None = None
) -> np.ndarray | None:
    """Validate/write ``set.json`` and build or load ``hud.png``."""
    set_path, hud_path = out / "set.json", out / "hud.png"
    if set_path.is_file():
        old = json.loads(set_path.read_text(encoding="utf-8"))
        changed = [k for k in _FIXED if old.get(k) != record[k]]
        if old.get("world", "day") != record.get("world", "day"):
            changed.append("world")
        if changed:
            msg = f"{out} holds a set drawn with other {', '.join(changed)}."
            raise ValueError(msg)
        record["hud_frames"] = old.get("hud_frames", [])
    else:
        used = _collect_hud_frames(hud_dirs, eval_dir=eval_dir)
        record["hud_frames"] = [p.name for p in used]
        if used:
            Image.fromarray(build_hud(used), "RGBA").save(hud_path)
    set_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    if hud_path.is_file():
        return np.asarray(Image.open(hud_path).convert("RGBA"))
    return None


def _load_done(out: Path, count: int) -> dict[int, dict[str, Any]]:
    """Load already-finished records from ``labels.json`` and ``progress.jsonl``."""
    done: dict[int, dict[str, Any]] = {}
    labels_path, progress_path = out / "labels.json", out / "progress.jsonl"
    if labels_path.is_file():
        data = json.loads(labels_path.read_text(encoding="utf-8"))
        for rec in data.get("records", []):
            done[int(rec["id"])] = rec
    if progress_path.is_file():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[int(rec["id"])] = rec
    frames_dir, masks_dir = out / "frames", out / "masks"
    for tmp in (*frames_dir.glob("*.tmp"), *masks_dir.glob("*.tmp")):
        tmp.unlink()
    return {
        idx: rec
        for idx, rec in done.items()
        if idx < count and (out / rec["image"]).is_file() and (masks_dir / rec["mask"]).is_file()
    }


def _run_jobs(
    renderer: FieldRenderer,
    seed: int,
    jobs: list[tuple[int, str, str, tuple[int, int], int]],
    workers: int,
    out: Path,
) -> dict[int, dict[str, Any]]:
    """Execute rendering jobs inline or across a spawn multiprocessing pool."""
    done: dict[int, dict[str, Any]] = {}
    progress_path = out / "progress.jsonl"
    if workers <= 1:
        global _renderer, _seed  # noqa: PLW0603
        _renderer = renderer
        _seed = seed
        with progress_path.open("a", encoding="utf-8") as progress:
            for job in jobs:
                rec = _draw_one(job)
                done[int(rec["id"])] = rec
                progress.write(json.dumps(rec) + "\n")
        return done

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    start = time.monotonic()
    with (
        progress_path.open("a", encoding="utf-8") as progress,
        mp.get_context("spawn").Pool(
            workers, initializer=_init_worker, initargs=(renderer, seed)
        ) as pool,
    ):
        for k, rec in enumerate(pool.imap_unordered(_draw_one, jobs, chunksize=4), start=1):
            done[int(rec["id"])] = rec
            progress.write(json.dumps(rec) + "\n")
            if k % 100 == 0 or k == len(jobs):
                progress.flush()
                rate = k / max(1e-6, time.monotonic() - start)
                log.info(f"{k}/{len(jobs)} drawn ({rate:.1f}/s)")
    return done


def synthesize_field(cfg: DictConfig) -> Path:
    """Synthesize a field segmentation dataset from Hydra config ``cfg``."""
    out = Path(cfg.out_dir)
    frames_dir = out / "frames"
    masks_dir = out / "masks"
    frames_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    world = str(cfg.get("world", "day"))
    if world not in {"day", "night"}:
        raise ValueError(f"Unknown world: {world}")
    buildings_dir = Path(cfg.buildings_dir)
    icons_dir = Path(cfg.icons_dir) if cfg.get("icons_dir") else None
    bubbles_dir = Path(cfg.bubbles_dir) if cfg.get("bubbles_dir") else None
    editor_path = Path(cfg.editor_ground) if cfg.get("editor_ground") else None
    hud_dirs = [Path(p) for p in cfg.get("hud_dirs", [])] if world == "day" else []
    eval_dir = Path(cfg.eval_dir) if cfg.get("eval_dir") else None
    refuse_eval(eval_dir, [out, buildings_dir, icons_dir, bubbles_dir, editor_path, *hud_dirs])

    image_size = (int(cfg.image_size[0]), int(cfg.image_size[1]))
    mask_size = (int(cfg.mask_size[0]), int(cfg.mask_size[1]))
    count = int(cfg.count)
    seed = int(cfg.seed)
    quality = int(cfg.quality)
    workers = int(cfg.workers)

    record: dict[str, Any] = {
        "world": world,
        "count": count,
        "seed": seed,
        "image_size": list(image_size),
        "mask_size": list(mask_size),
        "quality": quality,
    }
    hud = _prepare_set_and_hud(out, record, hud_dirs, eval_dir=eval_dir)

    classes = load_buildings(buildings_dir)
    bubbles = load_bubbles(bubbles_dir) if bubbles_dir and bubbles_dir.is_dir() else ()
    editor_ground = (
        Image.open(editor_path).convert("RGBA")
        if world == "day" and editor_path and editor_path.is_file()
        else None
    )
    village = VillageRenderer(
        buildings_dir,
        classes,
        editor_ground=editor_ground,
        config=VillageConfig(wall_runs=(4, 16), ground_jitter=0.12, p_obstacle_outside=0)
        if world == "night"
        else None,
        bubbles=bubbles,
        bubbles_dir=bubbles_dir,
    )
    if world == "night" and not (
        village.night_grounds and village.night_types and village.night_walls
    ):
        raise ValueError(
            "Builder base field synthesis requires night ground, buildings and walls."
        )
    synth_cfg = FieldSynthConfig(mask_size=mask_size, world=world)
    battle_cards = _build_battle_cards(icons_dir, seed, world=world)
    renderer = FieldRenderer(village=village, config=synth_cfg, hud=hud, battle_cards=battle_cards)

    done = _load_done(out, count)
    todo = [i for i in range(count) if i not in done]
    if todo:
        jobs = [(i, str(frames_dir), str(masks_dir), image_size, quality) for i in todo]
        done.update(_run_jobs(renderer, seed, jobs, workers, out))

    labels_payload = {
        "version": 1,
        "channels": list(NIGHT_FIELD_CHANNELS if world == "night" else FIELD_CHANNELS),
        "image_root": ".",
        "mask_root": "masks",
        "records": [done[i] for i in sorted(done)],
    }
    labels_path = out / "labels.json"
    tmp = labels_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(labels_payload), encoding="utf-8")
    tmp.replace(labels_path)
    (out / "progress.jsonl").unlink(missing_ok=True)

    preview_count = min(int(cfg.get("preview_count", 16)), count)
    if preview_count > 0:
        samples: list[FieldSample] = [
            renderer.render(default_rng(SeedSequence([seed, i]))) for i in range(preview_count)
        ]
        render_preview_sheet(samples, out / "preview.png")

    return out


@hydra.main(config_path=_CONFIG_DIR, config_name="synthesize_field.yaml", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for synthetic field dataset generation."""
    out = synthesize_field(cfg)
    OmegaConf.save(cfg, out / "hydra_config.yaml")
    log.info(f"Synthetic field dataset written to {out}")


if __name__ == "__main__":
    main()
