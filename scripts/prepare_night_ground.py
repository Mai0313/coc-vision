"""Prepare ground, deployment and wall masks for measured builder base openings in the frozen split."""

from __future__ import annotations

import csv
import json
from typing import Any
from pathlib import Path

from PIL import Image
import numpy as np

from coc_vision.data.components.field_synth import _dilate_3x3_grid, _rasterize_tile_grid
from coc_vision.data.components.village_synth import MAP_TILES, NIGHT_INSET
from coc_vision.models.components.field_geometry import (
    MAP_SLOPE,
    MASK_IGNORE,
    NIGHT_FIELD_CHANNELS,
    FieldLattice,
    encode_field_mask,
)


def prepare(root: Path) -> None:
    """Render measured ground and independent sprite annotations on the frozen splits."""
    source = root / "raw/night/20261212_geometry"
    split = root / "labels/20261212_night_split"
    dest = root / "labels/20261212_night_field_sprites"
    tiles = json.loads((source / "tiles.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    lists: dict[str, list[str]] = {}
    for name, filename in (("train", "camera.csv"), ("val", "val_camera.csv")):
        allowed = (split / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        with (source / filename).open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if [row["file"] for row in rows] != allowed:
            raise ValueError(f"{filename} does not match the frozen {name} list")
        ids = []
        for row in rows:
            if row["file"] not in tiles:
                continue
            stem = Path(row["file"]).stem
            ids.append(stem)
            records.append({
                "id": stem,
                "image": row["file"],
                "mask": f"{stem}.png",
                "stage": int(row["stage"]),
                "source": f"night_{name}",
                "scene": row["scene"],
                "paired": row["u_basis"] == row["v_basis"] == "pair",
                "center": [float(row["cx"]), float(row["cy"])],
                "tile_width": float(row["pitch"]),
            })
        lists[name] = ids

    dest.mkdir(parents=True)
    masks = dest / "masks"
    masks.mkdir()
    shape = (288, 512)
    y, x = (
        np.arange(n) * (size / n) + size / n / 2
        for n, size in zip(shape, (900, 1600), strict=True)
    )
    y = y[:, None]
    common = (y >= 727) | ((y < 105) & ((x < 240) | (x > 1370) | (abs(x - 800) < 110)))
    for record in records:
        lattice = FieldLattice.from_center(*record["center"], record["tile_width"] * MAP_SLOPE)
        ground = lattice.render_diamond_mask(shape, lo=NIGHT_INSET, hi=MAP_TILES - NIGHT_INSET)
        cells = tiles[record["image"]]
        wall = np.zeros((MAP_TILES, MAP_TILES), dtype=bool)
        occupied = np.zeros_like(wall)
        for i, j in cells["walls"]:
            wall[i, j] = True
        for i, j in cells["buildings"]:
            occupied[i, j] = True
        zone = _dilate_3x3_grid(occupied | wall)
        mask = encode_field_mask(
            ground,
            _rasterize_tile_grid(zone, lattice, shape),
            _rasterize_tile_grid(wall, lattice, shape),
        )
        if not record["paired"]:
            mask[..., 0] = MASK_IGNORE
        buttons = (x > 220) & (x < 751) if record["stage"] == 1 else x < 213
        mask[common | ((y > 590) & (y < 664) & buttons), 1:] = MASK_IGNORE
        Image.fromarray(mask).save(masks / record["mask"])
    for name, ids in lists.items():
        (dest / f"{name}.txt").write_text(
            "".join(f"{k}\n" for k in ids), encoding="utf-8", newline="\n"
        )
    payload = {
        "version": 1,
        "channels": list(NIGHT_FIELD_CHANNELS),
        "image_root": ".",
        "mask_root": "masks",
        "records": records,
    }
    (dest / "labels.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path("data/coc"))
