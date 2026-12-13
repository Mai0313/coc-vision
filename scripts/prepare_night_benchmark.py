"""Join reviewed builder base openings and targeted Clock Tower examples for evaluate."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def prepare(root: Path) -> None:
    """Keep the real battle stages and the two Clock Tower states separately scored."""
    night = root / "eval/night"
    own = root / "eval/night_own"
    dest = root / "eval/night_benchmark"
    sources = {}
    screens = []
    for name in ("labels.json", "followup.json"):
        for screen in json.loads((night / name).read_text(encoding="utf-8"))["screens"]:
            screens.append(screen)
            sources[screen["file"]] = night / "frames" / screen["file"]
    tower = json.loads((own / "clock_tower.json").read_text(encoding="utf-8"))
    for rec in tower["records"]:
        screens.append({
            "file": rec["file"],
            "screen": "clock_selected" if rec["selected"] else "clock",
            "world": "night",
            "target": tower["target"],
            "boxes": [{"box": rec["box"], "unit": tower["target"], "style": "4x4"}],
        })
        sources[rec["file"]] = own / "frames" / rec["file"]
    if len(sources) != len(screens):
        raise ValueError("Repeated frame in the builder base benchmark.")
    dest.mkdir(parents=True)
    frames = dest / "frames"
    frames.mkdir()
    for name, src in sources.items():
        shutil.copyfile(src, frames / name)
    (frames / "worlds.tsv").write_text(
        "".join(f"{Path(name).stem}\tnight\n" for name in sources), encoding="utf-8", newline="\n"
    )
    (dest / "labels.json").write_text(json.dumps({"screens": screens}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path("data/coc"))
