from __future__ import annotations

from typing import Any
from pathlib import Path
from dataclasses import field, asdict, dataclass
import json


@dataclass
class Unit:
    """One class of the card classifier: a unit of one village, with every icon that shows it."""

    index: int
    name: str
    en: str
    zh: str
    world: str
    kind: str
    data_ids: list[int] = field(default_factory=list)
    icons: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Return the `world/name` key that identifies the unit across both villages."""
        return f"{self.world}/{self.name}"

    def to_dict(self) -> dict[str, Any]:
        """Return the unit as a JSON-ready dictionary, its key included."""
        return {"key": self.key, **asdict(self)}


def load_units(icons_dir: str | Path) -> list[Unit]:
    """Read `manifest.json` in `icons_dir` and group its icons into units.

    A hero and its ability icon share a name and become one unit; the same name in the other
    village is another unit, since the caller restricts the choice to the current village.

    Args:
        icons_dir: Directory holding `manifest.json` and the icon files it names.

    Returns:
        The units in manifest order, indexed from 0.
    """
    manifest = json.loads((Path(icons_dir) / "manifest.json").read_text(encoding="utf-8"))
    units: dict[tuple[str, str], Unit] = {}
    for icon in manifest["icons"]:
        key = (icon["world"], icon["name"])
        unit = units.get(key)
        if unit is None:
            unit = units[key] = Unit(
                index=len(units),
                name=icon["name"],
                en=icon["en"],
                zh=icon["zh"],
                world=icon["world"],
                kind=icon["kind"],
            )
        if icon["data_id"] not in unit.data_ids:
            unit.data_ids.append(icon["data_id"])
        unit.icons.append(icon["file"])
    return list(units.values())


def unit_lookup(units: list[Unit]) -> dict[tuple[str, str], int]:
    """Map `(world, English name)` to a unit index, the way real-card labels name units.

    Args:
        units: Units returned by `load_units`.

    Returns:
        The lookup from `(world, en)` to the unit's index.
    """
    return {(u.world, u.en): u.index for u in units}
