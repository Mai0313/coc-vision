"""Freeze the December builder base openings by capture run for both field and village models."""

from __future__ import annotations

import csv
import sys
import shutil
import hashlib
from pathlib import Path
from collections import Counter

from coc_vision.data.components.eval_guard import exam_screens

_EXPECTED = {
    ("train", "1"): 272,
    ("train", "2"): 255,
    ("val", "1"): 26,
    ("val", "2"): 24,
    ("test", "1"): 56,
    ("test", "2"): 48,
}

# Keep both stages of each battle together. Later runs have not been screened for overlap.
_RUNS = {
    "2026-12-03-170628": "test",
    "2026-12-04-021653": "test",
    "2026-12-07-002935": "test",
    "2026-12-08-043028": "train",
    "2026-12-08-074559": "train",
    "2026-12-08-114336": "val",
    "2026-12-08-123119": "train",
    "2026-12-09-210614": "train",
    "2026-12-11-180105": "train",
    "2026-12-12-094545": "train",
    "2026-12-12-113608": "train",
    "2026-12-12-133958": "val",
}


def _checked_openings(root: Path) -> tuple[dict[str, list[str]], Counter[tuple[str, str]]]:
    frames = (root / "raw/screens").resolve()
    seen: set[str] = set()
    names: set[str] = set()
    worlds: dict[Path, set[str]] = {}
    counts: Counter[tuple[str, str]] = Counter()
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    with (root / "raw/night/20261212/openings.tsv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            rel, stage = row["file"], row["stage"]
            path = (root / rel).resolve()
            if Path(rel).is_absolute() or not path.is_relative_to(frames) or path.suffix != ".png":
                raise ValueError(f"Expected an opening under raw/screens: {rel}")
            folder = path.parent
            if folder not in worlds:
                lines = (folder / "worlds.tsv").read_text(encoding="utf-8").splitlines()
                worlds[folder] = {
                    line.removesuffix("\tnight") for line in lines if line.endswith("\tnight")
                }
            split = _RUNS.get(path.name[:17])
            if not split or stage not in {"1", "2"} or path.stem not in worlds[folder]:
                raise ValueError(f"Unknown night run, world or stage: {rel}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != row["sha256"] or digest in seen or path.name in names:
                raise ValueError(f"Changed or duplicate opening: {rel}")
            seen.add(digest)
            names.add(path.name)
            counts[split, stage] += 1
            splits[split].append(rel)
    if counts != _EXPECTED:
        raise ValueError(f"Unexpected counts for the December snapshot: {counts}")

    return splits, counts


def prepare(root: Path) -> Counter[tuple[str, str]]:
    """Check capture metadata and bytes before writing any lists or copying held-out frames."""
    labels = root / "labels/20261212_night_split"
    exams = root / "eval/night"
    for dest in (labels, exams):
        if dest.exists():
            raise FileExistsError(dest)

    splits, counts = _checked_openings(root)
    candidates = [root / rel for rel in splits["train"] + splits["val"]]
    if found := exam_screens(candidates, root / "eval"):
        raise ValueError(f"Opening already reserved for evaluation: {found[0]}")
    labels.mkdir(parents=True)
    for name in ("train", "val"):
        (labels / f"{name}.txt").write_text(
            "".join(f"{p}\n" for p in splits[name]), encoding="utf-8", newline="\n"
        )
    held_out = exams / "frames"
    held_out.mkdir(parents=True)
    with (held_out / "worlds.tsv").open("w", encoding="utf-8", newline="\n") as stream:
        for rel in splits["test"]:
            path = root / rel
            shutil.copyfile(path, held_out / path.name)
            stream.write(f"{path.stem}\tnight\n")
    return counts


if __name__ == "__main__":
    for (split, stage), count in sorted(prepare(Path("data/coc")).items()):
        sys.stdout.write(f"{split} stage {stage}: {count}\n")
