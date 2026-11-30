"""Draw home villages from the buildings folder: the ground, a dense base of buildings on the tile lattice, walls and clutter, with the box and class of every building.

The geometry is the README's Village Map Geometry: the map is 50 x 50 tiles whose two directions run at slope 0.75, buildings stand inside the 44-tile square between lines 3 and 47, a picture's `anchor` sits on its footprint's back (top) corner, pictures draw at `px per tile / tile_units` and back to front by the footprint's front corner. Tile corner `(i, j)` counts `i` toward the map's top corner and `j` toward its bottom corner from the left corner `(0, 0)`.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from pathlib import Path
from dataclasses import field, dataclass

from PIL import Image, ImageDraw, ImageFont
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    Font = ImageFont.FreeTypeFont | ImageFont.ImageFont

SCREEN_W, SCREEN_H = 1600, 900
MAP_TILES = 50
BUILD_LO, BUILD_HI = 3, 47
# Pictures are kept at this many px per tile and the village is drawn at it, then scaled to the screen's tile size once.
REF_TILE = 30.0
# A tile is 0.75 of its width tall, so a corner moves (t / 2, 0.375 t) per step.
_SLOPE = 0.375
# How many of each building a packed base holds at most, roughly as real bases of every town hall level do; a type not named holds one. Hidden Teslas stay hidden on a scouted village, and the teaser and upgrading looks of the Town Hall stand in for it now and then.
_TYPICAL = {
    "Cannon": 5,
    "Archer Tower": 5,
    "Mortar": 3,
    "Air Defense": 4,
    "Wizard Tower": 4,
    "Air Sweeper": 2,
    "Hidden Tesla": 0.15,
    "Bomb Tower": 2,
    "X-Bow": 3,
    "Inferno Tower": 2,
    "Scattershot": 2,
    "Spell Tower": 2,
    "Multi Archer Tower": 2,
    "Ricochet Cannon": 2,
    "Firespitter": 2,
    "Super Wizard Tower": 2,
    "Builders Hut": 5,
    "Gold Mine": 6,
    "Elixir Collector": 6,
    "Dark Elixir Drill": 3,
    "Gold Storage": 4,
    "Elixir Storage": 4,
    "Army Camp": 4,
    "Town Hall 18 Teaser": 0.05,
    "Town Hall 17 Upgrading": 0.05,
    "Barbarian King Altar": 0.3,
    "Archer Queen Altar": 0.3,
    "Grand Warden Altar": 0.3,
    "Royal Champion Altar": 0.3,
    "Sour Elixir Cauldron": 0.2,
    "Spiky Tower": 0.3,
    "Firecracker Tower": 0.3,
}
_TOWN_HALL_LOOKS = ("Town Hall 18 Teaser", "Town Hall 17 Upgrading")
# Building types that carry their clan's badge and name over them.
_CLAN_BADGE = "Clan Castle"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 "


@dataclass
class Building:
    """One building class: a home village building over the levels that look alike."""

    index: int
    class_id: str
    name: str
    en: str
    zh: str | None
    world: str
    kind: str
    levels: list[int]
    footprint: list[int]
    data_ids: list[int] = field(default_factory=list)
    pictures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Return the `world/class_id` key that identifies the class."""
        return f"{self.world}/{self.class_id}"

    @property
    def label(self) -> str:
        """Return the English name with the level range, such as `Cannon 7-8`."""
        a, b = self.levels
        return f"{self.en} {a}" if a == b else f"{self.en} {a}-{b}"

    def to_dict(self) -> dict[str, Any]:
        """Return the class as a JSON-ready dictionary for the label map."""
        return {
            "key": self.key,
            "index": self.index,
            "name": self.name,
            "en": self.en,
            "zh": self.zh,
            "world": self.world,
            "kind": self.kind,
            "class_id": self.class_id,
            "levels": self.levels,
            "footprint": self.footprint,
            "data_ids": self.data_ids,
        }


def load_buildings(buildings_dir: str | Path, first_index: int = 0) -> list[Building]:
    """Read `manifest.json` in `buildings_dir` and group the home village buildings' pictures into classes.

    Args:
        buildings_dir: The version folder holding `manifest.json`.
        first_index: Index of the first class, so building classes can follow other classes.

    Returns:
        One class per `class_id` of a `kind: building`, `world: day` picture, in manifest order.
    """
    manifest = json.loads((Path(buildings_dir) / "manifest.json").read_text(encoding="utf-8"))
    classes: dict[str, Building] = {}
    for pic in manifest["images"]:
        if pic["world"] != "day" or pic["kind"] != "building":
            continue
        b = classes.get(pic["class_id"])
        if b is None:
            b = classes[pic["class_id"]] = Building(
                index=first_index + len(classes),
                class_id=pic["class_id"],
                name=pic["name"],
                en=pic["en"] or pic["name"],
                zh=pic["zh"],
                world="day",
                kind="building",
                levels=list(pic["levels"]),
                footprint=list(pic["footprint"]),
                data_ids=[pic["data_id"]] if pic["data_id"] is not None else [],
            )
        b.pictures.append(pic)
    return list(classes.values())


def build_hud(frames: Sequence[str | Path], spread: float = 8.0, band_top: int = 727) -> np.ndarray:
    """Cut the HUD every frame shares out of real battle or scout screens of different villages.

    A pixel belongs to the HUD when it stays the same across the frames (three in four within `spread` of the median); the village under it changes from frame to frame. The card row's band (from `band_top` down) is left out, since the screens draw their own.

    Args:
        frames: 1600 x 900 screens of the same kind of view.
        spread: Mean absolute RGB distance from the median under which a pixel counts as unchanged.
        band_top: First row of the card row's band.

    Returns:
        A `(900, 1600, 4)` uint8 RGBA picture, transparent off the HUD.
    """
    stack = np.stack([
        np.asarray(Image.open(p).convert("RGB").resize((SCREEN_W, SCREEN_H)), np.uint8)
        for p in frames
    ])
    median = np.median(stack, axis=0).astype(np.float32)
    dev = np.zeros(stack.shape[:3], np.float32)
    for k in range(len(stack)):
        dev[k] = np.abs(stack[k].astype(np.float32) - median).mean(-1)
    steady = np.percentile(dev, 75, axis=0) < spread
    steady[band_top:] = False
    hud = np.zeros((SCREEN_H, SCREEN_W, 4), np.uint8)
    hud[..., :3] = median.astype(np.uint8)
    hud[..., 3] = steady * 255
    return hud


@dataclass
class VillageConfig:
    """Ranges and probabilities of the villages."""

    tile_px: tuple[float, float] = (24.0, 30.0)
    centre_x: tuple[float, float] = (640.0, 960.0)
    centre_y: tuple[float, float] = (320.0, 470.0)
    p_compact: float = 0.5
    p_packed: float = 0.75
    base_size: tuple[int, int] = (16, 44)
    density: tuple[float, float] = (0.5, 0.8)
    fill: tuple[float, float] = (0.5, 1.0)
    p_perimeter: float = 0.85
    wall_lines: tuple[int, int] = (1, 5)
    level_spread: float = 0.08
    p_mixed_levels: float = 0.15
    p_zone: float = 0.85
    zone_dark: tuple[float, float] = (0.7, 1.0)
    zone_checker: tuple[float, float] = (0.0, 0.12)
    zone_line: tuple[float, float] = (0.3, 0.9)
    p_badge: float = 0.9
    tombstones: tuple[int, int] = (0, 30)
    wall_runs: tuple[int, int] = (6, 60)
    obstacles: tuple[int, int] = (4, 40)
    p_obstacle_outside: float = 0.8
    decorations: tuple[int, int] = (0, 16)
    p_patch: float = 0.6
    p_editor_ground: float = 0.15
    ground_jitter: float = 0.35
    min_visible: float = 0.5
    min_partial: float = 0.15


@dataclass
class _Picture:
    image: Image.Image
    anchor: tuple[float, float]
    box: tuple[int, int, int, int] | None
    mask: np.ndarray


@dataclass
class _Item:
    picture: _Picture
    i0: int
    j0: int
    n: int
    label: int = -2  # class index, or -2 for clutter that is never boxed
    patch: bool = False

    @property
    def depth(self) -> tuple[int, int]:
        # Front corner (i0, j0 + n): lower on screen draws later; then left to right.
        return (self.j0 + self.n - self.i0, self.i0 + self.j0 + self.n)


def _composite(canvas: Image.Image, image: Image.Image, x: int, y: int) -> bool:
    """Alpha-composite `image` with its top left at `(x, y)` on `canvas`, either may hang off the other; return whether any of it landed."""
    if x >= canvas.width or y >= canvas.height or x + image.width <= 0 or y + image.height <= 0:
        return False
    sx, sy = max(0, -x), max(0, -y)
    w, h = min(image.width - sx, canvas.width - max(0, x)), min(image.height - sy, canvas.height - max(0, y))
    canvas.alpha_composite(image, (max(0, x), max(0, y)), (sx, sy, sx + w, sy + h))
    return True


def _corner(i: float, j: float, t: float) -> tuple[float, float]:
    """Return tile corner `(i, j)` relative to the map's centre, at `t` px per tile."""
    return ((i + j - MAP_TILES) * t / 2, (j - i) * _SLOPE * t)


def _chance(rng: np.random.Generator, p: float) -> bool:
    return bool(rng.random() < p)


class VillageRenderer:
    """Render 1600x900 home village screens: buildings on the tile lattice over a ground, with walls, obstacles and decorations.

    Args:
        buildings_dir: The version folder holding the buildings' `manifest.json`.
        classes: The building classes, from `load_buildings`.
        editor_ground: The empty layout-editor screen (26.0 px per tile, map centre at (820.6, 492.6)), or `None`.
        config: Ranges and probabilities.
        font: Returns a font at a size in pixels, for the clan name over a Clan Castle; Pillow's own font when `None`.
    """

    EDITOR_TILE = 26.0
    EDITOR_CENTRE = (820.6, 492.6)
    EDITOR_FLOOR = (100, 40, 1480, 650)

    def __init__(
        self,
        buildings_dir: str | Path,
        classes: Sequence[Building],
        editor_ground: Image.Image | None = None,
        config: VillageConfig | None = None,
        font: Callable[[np.random.Generator, int], Font] | None = None,
    ) -> None:
        self.root = Path(buildings_dir)
        self.font = font or (lambda _rng, size: ImageFont.load_default(size))
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.scale = REF_TILE / float(manifest["tile_units"])
        self.classes = list(classes)
        self.config = config or VillageConfig()
        self.editor_ground = None
        if editor_ground is not None:
            # Only the floor between the editor's buttons and above its tray.
            self.editor_ground = editor_ground.convert("RGBA")
            alpha = Image.new("L", self.editor_ground.size, 0)
            ImageDraw.Draw(alpha).rectangle(self.EDITOR_FLOOR, fill=255)
            self.editor_ground.putalpha(alpha)
        self.types: dict[str, list[Building]] = {}
        for b in self.classes:
            self.types.setdefault(b.name, []).append(b)
        for levels in self.types.values():
            levels.sort(key=lambda b: b.levels[0])
        self.names = {b.index: b.name for b in self.classes}
        self._cache: dict[str, _Picture] = {}
        pics = manifest["images"]
        self.walls: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
        for p in pics:
            if p["world"] == "day" and p["kind"] == "wall":
                self.walls.setdefault(tuple(p["levels"]), {})[p["variant"]] = p
        self.obstacles = [p for p in pics if p["world"] == "day" and p["kind"] == "obstacle"]
        self.tombstones = [p for p in self.obstacles if "TombStone" in p["name"]]
        self.decorations = [
            p for p in pics if p["world"] == "day" and p["kind"] == "decoration"
        ]
        self.grounds = self._grounds([p for p in pics if p["kind"] == "ground"])

    # Pictures.

    def _picture(self, pic: dict[str, Any]) -> _Picture:
        """Load a manifest picture at `REF_TILE` px per tile, with its anchor and opaque box."""
        cached = self._cache.get(pic["file"])
        if cached is not None:
            return cached
        with Image.open(self.root / pic["file"]) as im:
            image = im.convert("RGBA")
        size = (max(1, round(image.width * self.scale)), max(1, round(image.height * self.scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
        alpha = np.asarray(image)[..., 3]
        ys, xs = np.nonzero(alpha > 40)
        box = (
            (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            if len(xs)
            else None
        )
        ax, ay = pic["anchor"]
        out = _Picture(image, (ax * self.scale, ay * self.scale), box, alpha > 128)
        self._cache[pic["file"]] = out
        return out

    def _grounds(self, pics: list[dict[str, Any]]) -> list[list[tuple[Image.Image, tuple[float, float]]]]:
        """Load the day grounds as layers to stack, each with the point that sits on the map's centre.

        A ground whose middle is transparent (the scenery around the lawn) is centred on that hole; any other on its anchor.
        """
        day = [p for p in pics if p["world"] == "day"]
        layers: dict[str, list[tuple[Image.Image, tuple[float, float]]]] = {}
        for p in day:
            with Image.open(self.root / p["file"]) as im:
                image = im.convert("RGBA")
            image = image.resize(
                (round(image.width * self.scale), round(image.height * self.scale)),
                Image.Resampling.LANCZOS,
            )
            alpha = np.asarray(image)[..., 3]
            h, w = alpha.shape
            middle = alpha[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
            if (middle < 10).mean() > 0.5:
                ys, xs = np.nonzero(middle < 10)
                seed = (int(xs.mean()) + w // 3, int(ys.mean()) + h // 3)
                hole = Image.fromarray(((alpha < 10) * 255).astype(np.uint8)).copy()
                ImageDraw.floodfill(hole, seed, 128)
                ys, xs = np.nonzero(np.asarray(hole) == 128)
                centre = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
                layers.setdefault(p["name"], []).insert(0, (image, centre))
            else:
                ax, ay = p["anchor"]
                layers.setdefault(p["name"], []).append((image, (ax * self.scale, ay * self.scale)))
        return list(layers.values())

    # Layout.

    def _place(
        self, free: np.ndarray, n: int, rng: np.random.Generator, compact: bool, tries: int = 40
    ) -> tuple[int, int] | None:
        """Find a free `n` x `n` spot inside the buildable square, near the centre for compact bases."""
        span = BUILD_HI - BUILD_LO - n
        for _ in range(tries):
            if compact:
                i0, j0 = (int(np.clip(rng.normal(span / 2, span / 4.5), 0, span)) for _ in range(2))
            else:
                i0, j0 = (int(rng.integers(0, span + 1)) for _ in range(2))
            i0 += BUILD_LO
            j0 += BUILD_LO
            if free[i0 : i0 + n, j0 : j0 + n].all():
                free[i0 : i0 + n, j0 : j0 + n] = False
                return i0, j0
        return None

    def _roster(self, rng: np.random.Generator, q: float, mixed: bool) -> list[Building]:
        """Pick a base's buildings: about as many of each type as real bases hold, each at the base's level `q` in [0, 1] or, for a mixed base, at any level; the largest first."""
        fill = rng.uniform(*self.config.fill)
        names = []
        for name in self.types:
            typical = _TYPICAL.get(name, 1)
            names += [name] * int(rng.binomial(max(1, round(typical)), fill * min(1.0, typical)))
        looks = [n for n in names if n in _TOWN_HALL_LOOKS]
        if looks:
            # A base has one Town Hall, in one look.
            names = [n for n in names if n != "Town Hall" and n not in _TOWN_HALL_LOOKS] + looks[:1]
        picked = [self._level(names[int(k)], q, rng, mixed) for k in rng.permutation(len(names))]
        return sorted(picked, key=lambda b: -b.footprint[0])

    def _item(self, b: Building, spot: tuple[int, int], rng: np.random.Generator) -> _Item:
        pic = self._picture(b.pictures[int(rng.integers(len(b.pictures)))])
        return _Item(pic, spot[0], spot[1], int(b.footprint[0]), b.index, _chance(rng, self.config.p_patch))

    def _buildings(self, free: np.ndarray, rng: np.random.Generator, roster: list[Building]) -> list[_Item]:
        """Scatter a base's buildings over the buildable square, or around its middle for a compact base."""
        compact = _chance(rng, self.config.p_compact)
        items = []
        for b in roster:
            spot = self._place(free, int(b.footprint[0]), rng, compact)
            if spot is not None:
                items.append(self._item(b, spot, rng))
        return items

    def _level(self, name: str, q: float, rng: np.random.Generator, mixed: bool) -> Building:
        """Pick the class of a building type at the base's level `q` in [0, 1], or at any level for a mixed base."""
        levels = self.types[name]
        if mixed:
            return levels[int(rng.integers(len(levels)))]
        k = q * (len(levels) - 1) + rng.normal(0, self.config.level_spread * len(levels))
        return levels[int(np.clip(round(k), 0, len(levels) - 1))]

    def _packed(
        self, free: np.ndarray, rng: np.random.Generator, roster: list[Building]
    ) -> tuple[list[_Item], set[tuple[int, int]]]:
        """Lay a base the way players build one: walls around and across a square, its buildings packed inside, gravestones between them.

        Returns:
            The buildings and gravestones, and the wall cells.
        """
        cfg = self.config
        # The square fits its buildings at the density real bases are packed to.
        area = sum(int(b.footprint[0]) ** 2 for b in roster)
        s = round(np.sqrt(area / rng.uniform(*cfg.density))) + 2
        s = int(np.clip(s, cfg.base_size[0], min(cfg.base_size[1], BUILD_HI - BUILD_LO)))
        ai, aj = (int(rng.integers(BUILD_LO, BUILD_HI - s + 1)) for _ in range(2))
        cells: set[tuple[int, int]] = set()
        if _chance(rng, cfg.p_perimeter):
            for a in range(s):
                cells |= {(ai + a, aj), (ai + a, aj + s - 1), (ai, aj + a), (ai + s - 1, aj + a)}
        for axis in range(2):
            for _ in range(int(rng.integers(*cfg.wall_lines))):
                at = int(rng.integers(3, max(4, s - 3)))
                lo = int(rng.integers(0, s // 2))
                hi = int(rng.integers(min(lo + 3, s - 1), s))
                cells |= {(ai + at, aj + b) if axis == 0 else (ai + b, aj + at) for b in range(lo, hi + 1)}
        for c in cells:
            free[c] = False
        items = []
        for b in roster:
            n = int(b.footprint[0])
            spot = None
            for _ in range(40):
                i0 = int(np.clip(rng.integers(ai - 1, ai + s - n + 2), BUILD_LO, BUILD_HI - n))
                j0 = int(np.clip(rng.integers(aj - 1, aj + s - n + 2), BUILD_LO, BUILD_HI - n))
                if free[i0 : i0 + n, j0 : j0 + n].all():
                    free[i0 : i0 + n, j0 : j0 + n] = False
                    spot = (i0, j0)
                    break
            # What finds no room inside goes outside the walls, as builder huts and collectors often do.
            spot = spot or self._place(free, n, rng, compact=False)
            if spot is not None:
                items.append(self._item(b, spot, rng))
        for pic in self._sample(self.tombstones, cfg.tombstones, rng):
            for _ in range(10):
                i, j = int(rng.integers(ai, ai + s)), int(rng.integers(aj, aj + s))
                if free[i, j]:
                    free[i, j] = False
                    items.append(_Item(self._picture(pic), i, j, 1))
                    break
        return items, cells

    def _walls(
        self,
        free: np.ndarray,
        rng: np.random.Generator,
        q: float,
        cells: set[tuple[int, int]] | None = None,
    ) -> list[_Item]:
        """Lay wall pieces on `cells`, or on straight runs and rings of free tiles, each piece linked to its neighbours, near the base's level `q`."""
        if cells is None:
            cells = self._wall_cells(free, rng)
        if not cells or not self.walls:
            return []
        levels = sorted(self.walls)
        k = round(q * (len(levels) - 1) + rng.normal(0, 1))
        pieces = self.walls[levels[int(np.clip(k, 0, len(levels) - 1))]]
        items = []
        for i, j in cells:
            free[i, j] = False
            # `link1` reaches the front-right neighbour (j + 1), `link2` the front-left one (i - 1).
            right, left = (i, j + 1) in cells, (i - 1, j) in cells
            variant = {(False, False): "post", (True, False): "link1", (False, True): "link2", (True, True): "link3"}[(right, left)]
            pic = pieces.get(variant) or pieces.get("post")
            if pic is not None:
                items.append(_Item(self._picture(pic), i, j, 1))
        return items

    def _wall_cells(self, free: np.ndarray, rng: np.random.Generator) -> set[tuple[int, int]]:
        """Pick straight wall runs and rings on free tiles."""
        cfg = self.config
        cells: set[tuple[int, int]] = set()
        for _ in range(int(rng.integers(*cfg.wall_runs))):
            i, j = (int(rng.integers(BUILD_LO, BUILD_HI)) for _ in range(2))
            if _chance(rng, 0.4):
                h, w = (int(rng.integers(3, 16)) for _ in range(2))
                run = [(i + a, j) for a in range(h)] + [(i + a, j + w) for a in range(h + 1)]
                run += [(i, j + b) for b in range(w)] + [(i + h, j + b) for b in range(w)]
            else:
                length = int(rng.integers(3, 26))
                run = [(i + a, j) for a in range(length)] if _chance(rng, 0.5) else [(i, j + a) for a in range(length)]
            for c in run:
                if BUILD_LO <= c[0] < BUILD_HI and BUILD_LO <= c[1] < BUILD_HI and free[c]:
                    cells.add(c)
        return cells

    def _clutter(self, free: np.ndarray, rng: np.random.Generator) -> list[_Item]:
        """Scatter obstacles, mostly in the outer strip, and decorations on free tiles."""
        cfg = self.config
        items = []
        jobs = [(p, True) for p in self._sample(self.obstacles, cfg.obstacles, rng)]
        jobs += [(p, False) for p in self._sample(self.decorations, cfg.decorations, rng)]
        for pic, obstacle in jobs:
            n = int(pic["footprint"][0]) if pic.get("footprint") else None
            if n is None:
                with Image.open(self.root / pic["file"]) as im:
                    n = int(np.clip(round(im.width / 56), 1, 4))
            outside = obstacle and _chance(rng, cfg.p_obstacle_outside)
            for _ in range(20):
                i0, j0 = (int(rng.integers(0, MAP_TILES - n + 1)) for _ in range(2))
                inner = BUILD_LO <= i0 and i0 + n <= BUILD_HI and BUILD_LO <= j0 and j0 + n <= BUILD_HI
                if outside == inner or not free[i0 : i0 + n, j0 : j0 + n].all():
                    continue
                free[i0 : i0 + n, j0 : j0 + n] = False
                items.append(_Item(self._picture(pic), i0, j0, n))
                break
        return items

    @staticmethod
    def _sample(pics: list[dict[str, Any]], count: tuple[int, int], rng: np.random.Generator) -> list[dict[str, Any]]:
        if not pics:
            return []
        return [pics[int(k)] for k in rng.integers(0, len(pics), int(rng.integers(*count)))]

    # Drawing.

    def _ground(self, rng: np.random.Generator, t: float, centre: tuple[float, float]) -> Image.Image:
        """Return the ground under the screen at `t` px per tile with the map's centre at `centre`."""
        cfg = self.config
        f = t / REF_TILE
        w, h = round(SCREEN_W / f), round(SCREEN_H / f)
        ox, oy = centre[0] / f, centre[1] / f  # the map's centre on the reference canvas
        canvas = Image.new("RGBA", (w, h), tuple(int(c) for c in rng.integers(20, 90, 3)) + (255,))
        for image, (ax, ay) in self.grounds[int(rng.integers(len(self.grounds)))]:
            _composite(canvas, image, round(ox - ax), round(oy - ay))
        ground = canvas.resize((SCREEN_W, SCREEN_H), Image.Resampling.BILINEAR)
        if self.editor_ground is not None and _chance(rng, cfg.p_editor_ground):
            # The editor's floor, without its tray and buttons, laid over the map.
            e = t / self.EDITOR_TILE
            ex, ey = self.EDITOR_CENTRE
            box = (
                ex - centre[0] / e,
                ey - centre[1] / e,
                ex + (SCREEN_W - centre[0]) / e,
                ey + (SCREEN_H - centre[1]) / e,
            )
            floor = self.editor_ground.transform(
                (SCREEN_W, SCREEN_H), Image.Transform.EXTENT, box, Image.Resampling.BILINEAR
            )
            ground.alpha_composite(floor)
        ground = ground.convert("RGB")
        if _chance(rng, cfg.ground_jitter):
            # Other sceneries: shift the colours so the lawn is not always the classic green.
            arr = np.asarray(ground, np.float32)
            mix = np.eye(3) + rng.normal(0, 0.25, (3, 3))
            arr = arr @ mix.T * rng.uniform(0.6, 1.2)
            ground = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        return ground

    def _zone(
        self,
        screen: Image.Image,
        items: list[_Item],
        t: float,
        centre: tuple[float, float],
        rng: np.random.Generator,
    ) -> Image.Image:
        """Draw the ground a battle forbids deploying on: every tile within one of a building, darkened, often as a checkerboard of its tiles, inside a thin red line."""
        cfg = self.config
        taken = np.zeros((MAP_TILES + 2, MAP_TILES + 2), bool)
        for it in items:
            if it.label >= 0:
                taken[it.i0 : it.i0 + it.n + 2, it.j0 : it.j0 + it.n + 2] = True
        zone = taken[1:-1, 1:-1]
        # Each screen pixel's tile, inverting `_corner`: x gives i + j, y gives j - i.
        ys, xs = np.mgrid[0:SCREEN_H, 0:SCREEN_W].astype(np.float32) + 0.5
        u = 2 * (xs - centre[0]) / t + MAP_TILES
        v = (ys - centre[1]) / (_SLOPE * t)
        fi, fj = np.floor((u - v) / 2).astype(np.int32), np.floor((u + v) / 2).astype(np.int32)
        inside = (fi >= 0) & (fi < MAP_TILES) & (fj >= 0) & (fj < MAP_TILES)
        mask = np.zeros(inside.shape, bool)
        mask[inside] = zone[fi[inside], fj[inside]]
        arr = np.asarray(screen, np.float32).copy()
        arr[mask] *= rng.uniform(*cfg.zone_dark)
        arr[mask & ((fi + fj) % 2 == 0)] *= 1 + rng.uniform(*cfg.zone_checker)
        edge = np.zeros_like(mask)
        edge[:-1] |= mask[:-1] != mask[1:]
        edge[:, :-1] |= mask[:, :-1] != mask[:, 1:]
        a = rng.uniform(*cfg.zone_line)
        arr[edge] = arr[edge] * (1 - a) + np.asarray([210.0, 40.0, 30.0]) * a
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

    def _badge(self, screen: Image.Image, box: tuple[float, float, float, float], rng: np.random.Generator) -> None:
        """Draw a clan's badge, a shield with the clan's level on top, and its name in large outlined letters over a Clan Castle."""
        x1, y1, x2, y2 = box
        w = x2 - x1
        cx, cy = (x1 + x2) / 2, y1 + (y2 - y1) * rng.uniform(0.3, 0.5)
        r = w * rng.uniform(0.22, 0.3)
        draw = ImageDraw.Draw(screen)
        colour = lambda lo, hi: tuple(int(c) for c in rng.integers(lo, hi, 3))  # noqa: E731
        shield = [(-1.0, -0.9), (1.0, -0.9), (1.0, 0.2), (0.0, 1.0), (-1.0, 0.2)]
        draw.polygon([(cx + a * r, cy + b * r) for a, b in shield], fill=colour(20, 200), outline=colour(150, 255), width=max(1, round(r / 6)))
        inner = r * rng.uniform(0.35, 0.6)
        draw.ellipse((cx - inner, cy - inner, cx + inner, cy + inner), fill=colour(40, 255))
        hx, hy, hr = cx, cy - 0.9 * r, r * 0.42
        draw.regular_polygon((hx, hy, hr), 6, fill=colour(20, 90), outline=(230, 230, 240))
        draw.text((hx, hy), str(int(rng.integers(1, 40))), font=self.font(rng, max(6, round(hr * 1.1))), fill="white", anchor="mm")
        name = "".join(_LETTERS[int(k)] for k in rng.integers(0, len(_LETTERS), int(rng.integers(3, 15)))).strip() or "Clan"
        fill = (255, 255, 255) if _chance(rng, 0.7) else (255, 240, 150)
        size = max(7, round(w * rng.uniform(0.26, 0.4)))
        draw.text((cx, cy + 1.25 * r), name, font=self.font(rng, size), fill=fill, anchor="mm", stroke_width=max(1, size // 8), stroke_fill=(30, 25, 30))

    def render(
        self,
        rng: np.random.Generator,
        buildings: bool = True,
        cover: np.ndarray | None = None,
    ) -> tuple[Image.Image, np.ndarray, np.ndarray]:
        """Draw one village screen.

        Args:
            rng: Source of randomness.
            buildings: Whether to put buildings on it, or only walls and clutter.
            cover: A `(900, 1600)` bool mask of what the caller will draw over the village; a building hidden under it is boxed by what stays visible.

        Returns:
            The RGB screen, the buildings' boxes as `(n, 4)` `x1, y1, x2, y2` screen pixels, and their class indices; -1 marks a building too hidden to charge a detector for.
        """
        cfg = self.config
        t = float(rng.uniform(*cfg.tile_px))
        centre = (float(rng.uniform(*cfg.centre_x)), float(rng.uniform(*cfg.centre_y)))
        screen = self._ground(rng, t, centre)
        free = np.ones((MAP_TILES, MAP_TILES), bool)
        # The base's level, which every building and wall follows.
        q = float(rng.random())
        roster = self._roster(rng, q, _chance(rng, cfg.p_mixed_levels)) if buildings else []
        if buildings and _chance(rng, cfg.p_packed):
            items, cells = self._packed(free, rng, roster)
            items += self._walls(free, rng, q, cells)
        else:
            items = self._buildings(free, rng, roster)
            items += self._walls(free, rng, q)
        items += self._clutter(free, rng)
        items.sort(key=lambda it: it.depth)
        if buildings and _chance(rng, cfg.p_zone):
            screen = self._zone(screen, items, t, centre, rng)

        f = t / REF_TILE
        w, h = round(SCREEN_W / f), round(SCREEN_H / f)
        ox, oy = centre[0] / f, centre[1] / f
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ids = np.zeros((h, w), np.int16)
        patches = ImageDraw.Draw(layer)
        boxed: list[tuple[int, tuple[float, float, float, float], int]] = []
        for k, it in enumerate(items, start=1):
            pic = it.picture
            bx, by = _corner(it.i0 + it.n, it.j0, REF_TILE)
            x, y = round(ox + bx - pic.anchor[0]), round(oy + by - pic.anchor[1])
            if it.patch:
                corners = [
                    _corner(a, b, REF_TILE)
                    for a, b in ((it.i0, it.j0), (it.i0 + it.n, it.j0), (it.i0 + it.n, it.j0 + it.n), (it.i0, it.j0 + it.n))
                ]
                shade = tuple(int(c) for c in rng.integers(40, 110, 3)) + (int(rng.integers(30, 110)),)
                patches.polygon([(ox + cx, oy + cy) for cx, cy in corners], fill=shade)
            if not _composite(layer, pic.image, x, y):
                continue
            x0, y0 = max(0, x), max(0, y)
            m = pic.mask[y0 - y : min(h, y + pic.image.height) - y, x0 - x : min(w, x + pic.image.width) - x]
            region = ids[y0 : y0 + m.shape[0], x0 : x0 + m.shape[1]]
            region[m] = k if it.label >= 0 else 0
            if it.label >= 0 and pic.box is not None:
                b = pic.box
                boxed.append((k, (x + b[0], y + b[1], x + b[2], y + b[3]), it.label))
        layer = layer.resize((SCREEN_W, SCREEN_H), Image.Resampling.BILINEAR)
        screen.paste(layer, (0, 0), layer)
        for _, (x1, y1, x2, y2), label in boxed:
            if self.names.get(label) == _CLAN_BADGE and _chance(rng, cfg.p_badge):
                self._badge(screen, (x1 * f, y1 * f, x2 * f, y2 * f), rng)

        boxes, labels = [], []
        if boxed:
            on_screen = np.asarray(
                Image.fromarray(ids).resize((SCREEN_W, SCREEN_H), Image.Resampling.NEAREST)
            )
            shown = on_screen if cover is None else np.where(cover, 0, on_screen)
            counts = np.bincount(shown.ravel(), minlength=len(items) + 1)
            uncovered = np.bincount(on_screen.ravel(), minlength=len(items) + 1)
            for k, (x1, y1, x2, y2), label in boxed:
                whole = max(float(items[k - 1].picture.mask.sum()) * f * f, 1.0)
                seen = counts[k] / whole
                if seen < cfg.min_partial:
                    # Mostly under the HUD or the card row, where it still shows dimmed or in gaps: a box no detection is charged for.
                    if uncovered[k] / whole < cfg.min_partial:
                        continue
                    shown_k, label = on_screen, -1
                else:
                    shown_k = shown
                # The box is the picture's extent, shrunk to the part neither covered nor off screen.
                sx1, sy1 = max(0, int(x1 * f)), max(0, int(y1 * f))
                sx2, sy2 = min(SCREEN_W, int(np.ceil(x2 * f))), min(SCREEN_H, int(np.ceil(y2 * f)))
                ys, xs = np.nonzero(shown_k[sy1:sy2, sx1:sx2] == k)
                if not len(xs):
                    continue
                if seen > 0.97:
                    xs, ys = np.asarray([0, sx2 - sx1 - 3]), np.asarray([0, sy2 - sy1 - 3])
                box = (
                    max(x1 * f, sx1 + xs.min() - 1.0),
                    max(y1 * f, sy1 + ys.min() - 1.0),
                    min(x2 * f, sx1 + xs.max() + 2.0),
                    min(y2 * f, sy1 + ys.max() + 2.0),
                )
                if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                    continue
                boxes.append(box)
                labels.append(label if seen >= cfg.min_visible and label >= 0 else -1)
        return (
            screen,
            np.asarray(boxes, np.float32).reshape(-1, 4),
            np.asarray(labels, np.int64),
        )
