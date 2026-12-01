"""The `eval/` folder is the test set: nothing under it feeds training, validation, the HUD or a background."""

from __future__ import annotations

from typing import TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    from collections.abc import Iterable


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
