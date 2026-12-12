"""The `eval/` folder is the test set: nothing under it feeds training, validation, the HUD or a background."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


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
    if not exams:
        return []
    names = {p.name.casefold() for p in exams}
    # Only files of the same size can hold the same bytes, so only those are read.
    sizes = {p.stat().st_size for p in paths} & {p.stat().st_size for p in exams}
    digests = {_digest(p) for p in exams if p.stat().st_size in sizes}
    return [
        p
        for p in paths
        if p.name.casefold() in names or (p.stat().st_size in sizes and _digest(p) in digests)
    ]


def refuse_night_exams(eval_dir: str | Path | None, paths: Iterable[Path]) -> None:
    """Reject originals and renamed copies of builder base exams mixed with training frames."""
    if eval_dir is None:
        return
    frames = Path(eval_dir) / "night/frames"
    if frames.is_dir() and (found := exam_screens(list(paths), frames)):
        raise ValueError(f"Reserved builder base exam: {found[0]}")


def refuse_eval(eval_dir: str | Path | None, paths: Iterable[str | Path | None]) -> None:
    """Raise if any of `paths` is `eval_dir` or lies under it.

    Args:
        eval_dir: The test set's folder, or `None` for no check.
        paths: Files or folders a training run reads; `None` entries are skipped.

    Raises:
        ValueError: If a path lies under `eval_dir`.
    """
    if eval_dir is None:
        return
    eval_root = Path(eval_dir).resolve()
    inside = sorted({str(p) for p in paths if p is not None and Path(p).resolve().is_relative_to(eval_root)})
    if inside:
        msg = f"Nothing under {eval_root} is trained on, validated on or used as a source: {inside}"
        raise ValueError(msg)
