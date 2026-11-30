"""Write a synthetic screen set to disk: screens at the network's input size with every box and class in one labels file, drawn once and read back by any training run.

The set is a folder holding `frames/<index>.jpg`, `labels.json` in the format of `exams/*/labels.json`, and `set.json` with everything needed to draw it again. Screen `i` is drawn from the seed and `i` alone, so a stopped run resumes where it stopped and the same settings draw the same set.
"""

from __future__ import annotations

import os
import sys
import json
import time
import ctypes
import signal
from typing import TYPE_CHECKING, Any, cast
from pathlib import Path
import subprocess
import multiprocessing as mp

from PIL import Image
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from coc_vision.utils import RankedLogger, setup_project_root
from coc_vision.data.components.village_synth import build_hud

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from coc_vision.data.unit_icon_datamodule import UnitIconDataModule
    from coc_vision.data.components.unit_icon_datasets import SyntheticScreens

_PROJECT_ROOT = setup_project_root(__file__)
_CONFIG_DIR = str(_PROJECT_ROOT / "configs")

log = RankedLogger(__name__, rank_zero_only=True)

# Settings that change what the screens look like; a resumed set must keep them. `count` may grow.
_FIXED = ("seed", "image_size", "quality", "data", "classes", "commit")
_BELOW_NORMAL_PRIORITY_CLASS = 0x4000


def _lower_priority() -> None:
    """Run this process, and the processes it starts, below normal priority."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _BELOW_NORMAL_PRIORITY_CLASS)
    else:
        os.nice(10)


def _commit() -> str | None:
    """Return the checkout's commit, marked `-dirty` when it has uncommitted changes, or `None` outside git."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40"],  # noqa: S607
            cwd=_PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _relative(value: Any, root: Path) -> Any:  # noqa: ANN401
    """Return `value` with every path under `root` written relative to it, so the record holds on any machine."""
    if isinstance(value, dict):
        return {k: _relative(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [_relative(v, root) for v in value]
    if isinstance(value, str):
        try:
            return Path(value).resolve().relative_to(root.resolve()).as_posix()
        except (ValueError, OSError):
            return value
    return value


_screens: SyntheticScreens | None = None
_classes: list[dict[str, Any]] = []


def _init_worker(screens: SyntheticScreens, classes: list[dict[str, Any]]) -> None:
    global _screens, _classes  # noqa: PLW0603
    _lower_priority()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    _screens = screens
    _classes = classes


def _draw(job: tuple[int, str, tuple[int, int], int]) -> dict[str, Any]:
    """Draw screen `index`, write it as JPEG and return its entry for `labels.json`."""
    index, frames_dir, (height, width), quality = job
    screen, boxes, labels, world, kind = cast("SyntheticScreens", _screens).draw(index)
    sx, sy = width / screen.width, height / screen.height
    name = f"{index:06d}.jpg"
    path = Path(frames_dir) / name
    tmp = path.with_suffix(".tmp")
    screen.resize((width, height), Image.Resampling.BILINEAR).save(tmp, "JPEG", quality=quality)
    tmp.replace(path)
    entries = []
    for (x1, y1, x2, y2), label in zip(boxes.tolist(), labels.tolist(), strict=True):
        c = _classes[label] if label >= 0 else None
        if c is None:
            # Only a building too hidden to charge for goes unlabelled.
            style = "building"
        elif c.get("kind") == "building":
            style = "{}x{}".format(*c["footprint"])
        else:
            style = "battle" if kind == "battle" else "tile"
        box = np.clip(np.asarray([x1 * sx, y1 * sy, x2 * sx, y2 * sy]), 0, [width, height] * 2)
        entries.append({
            "box": [round(float(v), 1) for v in box],
            "unit": None if c is None else c.get("class_id", c["en"]),
            "key": None if c is None else c["key"],
            "style": style,
        })
    return {"index": index, "file": name, "screen": kind, "world": world, "boxes": entries}


def _record(
    data: UnitIconDataModule, out: Path, record: dict[str, Any], root: Path
) -> np.ndarray | None:
    """Write `set.json`, refusing a folder drawn with other settings, and return the set's HUD, cut once into `hud.png`."""
    record_path, hud_path = out / "set.json", out / "hud.png"
    if record_path.is_file():
        old = json.loads(record_path.read_text(encoding="utf-8"))
        changed = [k for k in _FIXED if old.get(k) != record[k]]
        if changed:
            msg = (
                f"{out} holds a set drawn with other {', '.join(changed)}; draw into a new folder."
            )
            raise ValueError(msg)
        record["hud_frames"] = old["hud_frames"]
    else:
        # The HUD is cut once and kept with the set: the folders it is cut from keep growing.
        used = data.hud_frames()
        record["hud_frames"] = [_relative(str(p), root) for p in used]
        if used:
            Image.fromarray(build_hud(used), "RGBA").save(hud_path)
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return np.asarray(Image.open(hud_path).convert("RGBA")) if record["hud_frames"] else None


def _drawn(out: Path, count: int) -> dict[int, dict[str, Any]]:
    """Return the entries of the screens already written, from `labels.json` and the progress a stopped run left."""
    done: dict[int, dict[str, Any]] = {}
    labels_path, progress_path = out / "labels.json", out / "progress.jsonl"
    if labels_path.is_file():
        for s in json.loads(labels_path.read_text(encoding="utf-8"))["screens"]:
            done[int(s["index"])] = s
    if progress_path.is_file():
        for line in progress_path.read_text(encoding="utf-8").splitlines():
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                # A run killed mid-write leaves half a line; that screen is drawn again, the same.
                continue
            done[int(s["index"])] = s
    frames = out / "frames"
    for tmp in frames.glob("*.tmp"):
        tmp.unlink()
    return {i: s for i, s in done.items() if i < count and (frames / s["file"]).is_file()}


def _draw_all(  # noqa: PLR0913, PLR0917
    screens: SyntheticScreens,
    classes: list[dict[str, Any]],
    jobs: list[tuple[int, str, tuple[int, int], int]],
    workers: int,
    progress_path: Path,
    done: dict[int, dict[str, Any]],
    count: int,
) -> None:
    """Draw the jobs in worker processes, adding each entry to `done` and to the progress file as it lands."""
    # One thread per worker: the workers already fill the cores they are given.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    start = time.monotonic()
    with (
        progress_path.open("a", encoding="utf-8") as progress,
        mp.get_context("spawn").Pool(
            workers, initializer=_init_worker, initargs=(screens, classes)
        ) as pool,
    ):
        try:
            for k, entry in enumerate(pool.imap_unordered(_draw, jobs, chunksize=4), start=1):
                done[entry["index"]] = entry
                progress.write(json.dumps(entry) + "\n")
                if k % 100 == 0 or k == len(jobs):
                    progress.flush()
                    rate = k / (time.monotonic() - start)
                    log.info(
                        f"{len(done)}/{count} screens, {rate:.1f}/s, {(len(jobs) - k) / rate / 60:.1f} min left."
                    )
        except KeyboardInterrupt:
            pool.terminate()
            progress.flush()
            log.info(f"Stopped at {len(done)} of {count} screens; run again to resume.")
            raise


def synthesize(  # noqa: PLR0913, PLR0917
    data: UnitIconDataModule,
    out_dir: str | Path,
    count: int,
    seed: int,
    workers: int,
    quality: int,
    settings: dict[str, Any],
    coc_data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Draw `count` screens into `out_dir`, resuming any screens already there.

    Args:
        data: The datamodule whose art and settings draw the screens.
        out_dir: The set's folder.
        count: Number of screens the set holds when done.
        seed: The set's seed; screen `i` is drawn from `(seed, i)`.
        workers: Worker processes, each below normal priority; this process keeps its own.
        quality: JPEG quality.
        settings: The data config as composed, recorded in `set.json`.
        coc_data_dir: Root the recorded paths are written relative to.

    Returns:
        The set's record, as written to `set.json`.

    Raises:
        ValueError: If `out_dir` holds a set drawn with other settings.
    """
    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    root = Path(coc_data_dir) if coc_data_dir else out
    classes = data.labels["classes"]
    record = {
        "count": count,
        "seed": seed,
        "image_size": list(data.image_size),
        "frame": {"width": 1600, "height": 900},
        "quality": quality,
        "data": _relative(settings, root),
        "classes": [c["key"] for c in classes],
        "commit": _commit(),
    }
    hud = _record(data, out, record, root)
    done = _drawn(out, count)
    todo = [i for i in range(count) if i not in done]
    log.info(
        f"{len(done)} of {count} screens already drawn; drawing {len(todo)} with {workers} workers."
    )
    start = time.monotonic()
    progress_path = out / "progress.jsonl"
    if todo:
        screens = data.synthetic(count, seed=seed, hud=hud)
        jobs = [(i, str(out / "frames"), data.image_size, quality) for i in todo]
        _draw_all(screens, classes, jobs, workers, progress_path, done, count)
    labels_path = out / "labels.json"
    tmp = labels_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"screens": [done[i] for i in sorted(done)]}), encoding="utf-8")
    tmp.replace(labels_path)
    progress_path.unlink(missing_ok=True)
    log.info(f"Wrote {len(done)} screens to {out} in {time.monotonic() - start:.0f} s.")
    return record


@hydra.main(config_path=_CONFIG_DIR, config_name="synthesize.yaml", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Write a synthetic screen set to disk.

    Args:
        cfg: A DictConfig configuration composed by Hydra.
    """
    data = hydra.utils.instantiate(cfg.data)
    settings = cast("dict[str, Any]", OmegaConf.to_container(cfg.data, resolve=True))
    synthesize(
        data,
        cfg.out_dir,
        count=int(cfg.count),
        seed=int(cfg.seed),
        workers=int(cfg.workers),
        quality=int(cfg.quality),
        settings=settings,
        coc_data_dir=cfg.paths.coc_data_dir,
    )


if __name__ == "__main__":
    main()
