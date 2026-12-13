"""Draw home villages from the buildings folder: the ground, a dense base of buildings on the tile lattice, walls and clutter, with the box and class of every building.

The geometry is the README's Village Map Geometry: the map is 50 x 50 tiles whose two directions run at slope 0.75, buildings stand inside the 44-tile square between lines 3 and 47, a picture's `anchor` sits on its footprint's back (top) corner, pictures draw at `px per tile / tile_units` and back to front by the footprint's front corner. Tile corner `(i, j)` counts `i` toward the map's top corner and `j` toward its bottom corner from the left corner `(0, 0)`.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from pathlib import Path
from collections import deque
from dataclasses import field, dataclass

from PIL import Image, ImageDraw, ImageFont
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    Font = ImageFont.FreeTypeFont | ImageFont.ImageFont

SCREEN_W, SCREEN_H = 1600, 900
MAP_TILES = 50
NIGHT_INSET = 8  # The 34-tile inner ground sits at the centre of the renderer canvas.
BUILD_LO, BUILD_HI = 3, 47
# Pictures are kept at this many px per tile and the village is drawn at it, then scaled to the screen's tile size once.
REF_TILE = 30.0
# A tile is 0.75 of its width tall, so a corner moves (t / 2, 0.375 t) per step.
_SLOPE = 0.375
_DETECTABLE_BUBBLES = frozenset({"collector", "marker", "notice"})
_OVERLAY_BUBBLES = frozenset({"event", "bar", "text_bubble"})
_COLLECTOR_BUBBLES = {
    "Gold Mine": ("day_gold", "day_gold_full"),
    "Elixir Collector": ("day_elixir", "day_elixir_full"),
    "Dark Elixir Drill": ("day_dark_elixir", "day_dark_elixir_full"),
    "Clan Castle": ("day_treasury_full",),
    "Builders Hut": ("day_villager_ready", "upgrade_available"),
    "Helper Hut": ("day_villager_ready", "upgrade_available"),
    "Crafting Station": ("day_capital_resource", "day_capital_resource_full"),
    "Town Hall": ("day_capital_resource", "day_capital_resource_full"),
    "BB Gold Mine": ("night_gold", "night_gold_full"),
    "BB Elixir Collector": ("night_elixir", "night_elixir_full"),
    "BB Gem Mine": ("night_gem", "night_gem_full"),
    "BB Clock Tower": ("night_clock_tower_boost",),
    "BB Healing Hut": ("upgrade_available", "generic_claim"),
    "BB Elixir Storage": ("night_cart_attacked",),
    "BB Builder Hall": ("night_cart_attacked",),
}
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
    "Helper Hut": 1,
    "Crafting Station": 1,
    "Gold Mine": 6,
    "Elixir Collector": 6,
    "Dark Elixir Drill": 3,
    "Gold Storage": 4,
    "Elixir Storage": 4,
    "Army Camp": 4,
    "BB Gold Mine": 3,
    "BB Elixir Collector": 3,
    "BB Gem Mine": 1,
    "BB Clock Tower": 1,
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


def load_buildings(buildings_dir: str | Path, first_index: int = 0, world: str = "day") -> list[Building]:
    """Read `manifest.json` in `buildings_dir` and group one village's building pictures into classes.

    Args:
        buildings_dir: The version folder holding `manifest.json`.
        first_index: Index of the first class, so building classes can follow other classes.
        world: Village to load (day or night).

    Returns:
        One class per `class_id` of a building in this world, in manifest order.
    """
    manifest = json.loads((Path(buildings_dir) / "manifest.json").read_text(encoding="utf-8"))
    classes: dict[str, Building] = {}
    for pic in manifest["images"]:
        if pic["world"] != world or pic["kind"] != "building":
            continue
        b = classes.get(pic["class_id"])
        if b is None:
            b = classes[pic["class_id"]] = Building(
                index=first_index + len(classes),
                class_id=pic["class_id"],
                name=pic["name"],
                en=pic["en"] or pic["name"],
                zh=pic["zh"],
                world=world,
                kind="building",
                levels=list(pic["levels"]),
                footprint=list(pic["footprint"]),
                data_ids=[pic["data_id"]] if pic["data_id"] is not None else [],
            )
        b.pictures.append(pic)
    return list(classes.values())


@dataclass
class Bubble:
    """One overhead village indicator bubble class."""

    index: int
    class_id: str
    raw_id: str
    name: str
    en: str
    zh: str | None
    world: str
    bubble_kind: str
    full: bool
    file: str
    anchor: tuple[int, int] = (28, 41)
    size: tuple[int, int] = (56, 66)

    @property
    def key(self) -> str:
        """Return the `world/bubble/id` key that identifies the class."""
        return f"{self.world}/bubble/{self.raw_id}"

    @property
    def label(self) -> str:
        """Return a human-readable label for diagnostics."""
        if self.name == "BoatNotice":
            return "Boat Notice"
        if self.full and "full" not in self.en.lower():
            return f"{self.en} (Full)"
        return self.en

    def to_dict(self) -> dict[str, Any]:
        """Return the bubble as a JSON-ready dictionary for the label map."""
        return {
            "key": self.key,
            "index": self.index,
            "name": self.name,
            "en": self.en,
            "zh": self.zh,
            "world": self.world,
            "kind": "bubble",
            "bubble_kind": self.bubble_kind,
            "class_id": self.class_id,
            "full": self.full,
        }


def load_bubbles(bubbles_dir: str | Path, first_index: int = 0) -> list[Bubble]:
    """Read `manifest.json` in `bubbles_dir` and expand detectable bubbles per village.

    Args:
        bubbles_dir: Directory holding `manifest.json` and bubble PNGs.
        first_index: Index of the first bubble class after units and buildings.

    Returns:
        Detectable `collector`, `marker`, and `notice` bubble classes in manifest order.
    """
    manifest = json.loads((Path(bubbles_dir) / "manifest.json").read_text(encoding="utf-8"))
    bubbles: list[Bubble] = []
    for entry in manifest["bubbles"]:
        if entry["kind"] not in _DETECTABLE_BUBBLES:
            continue
        worlds = ("day", "night") if entry["world"] == "shared" else (entry["world"],)
        en = entry.get("en") or entry["name"]
        for w in worlds:
            raw_id = str(entry["class_id"])
            bubbles.append(
                Bubble(
                    index=first_index + len(bubbles),
                    class_id=f"bubble_{raw_id}",
                    raw_id=raw_id,
                    name=str(entry["name"]),
                    en=str(en),
                    zh=entry.get("zh"),
                    world=w,
                    bubble_kind=str(entry["kind"]),
                    full=bool(entry.get("full", False)),
                    file=str(entry["file"]),
                    anchor=(int(entry["anchor"][0]), int(entry["anchor"][1])),
                    size=(int(entry["size"][0]), int(entry["size"][1])),
                )
            )
    return bubbles


def _black_matte_seed(dark: np.ndarray) -> np.ndarray:
    """Return a mask of contiguous flat pure-black additive glow backing patches (>= 200 px)."""
    h, w = dark.shape
    visited = np.zeros((h, w), dtype=bool)
    seed = np.zeros((h, w), dtype=bool)
    for y0 in range(h):
        for x0 in range(w):
            if not dark[y0, x0] or visited[y0, x0]:
                continue
            comp: list[tuple[int, int]] = []
            q: deque[tuple[int, int]] = deque([(y0, x0)])
            visited[y0, x0] = True
            while q:
                y, x = q.popleft()
                comp.append((y, x))
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and dark[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if len(comp) >= 200:
                for y, x in comp:
                    seed[y, x] = True
    return seed


def _clean_additive_black_mattes(rgba: np.ndarray) -> np.ndarray:
    """Turn opaque rectangular black additive-glow backing patches into smooth alpha."""
    max_c = rgba[..., :3].max(axis=2)
    a = rgba[..., 3]
    dark = (max_c <= 2) & (a > 200)
    if int(dark.sum()) < 200:
        return rgba
    seed = _black_matte_seed(dark)
    if not seed.any():
        return rgba
    out = rgba.copy()
    region = seed.copy()
    blue_glow = (out[..., 2] > out[..., 0] + 15) & (max_c <= 140)
    for _ in range(3):
        padded = np.pad(region, 1)
        nbr = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:] | region
        region = nbr & ((max_c <= 28) | blue_glow) & (a > 10)
    ry, rx = np.nonzero(region | seed)
    scale = np.clip(max_c[ry, rx].astype(np.float32) / 48.0, 0.0, 1.0)
    new_a = (out[ry, rx, 3].astype(np.float32) * scale).astype(np.uint8)
    out[ry, rx, 3] = new_a
    nz = new_a > 0
    for ch in range(3):
        c = out[ry[nz], rx[nz], ch].astype(np.float32) / np.maximum(scale[nz], 0.15)
        out[ry[nz], rx[nz], ch] = np.clip(c, 0, 255).astype(np.uint8)
    return out


def build_hud(
    frames: Sequence[str | Path], spread: float = 8.0, band_top: int = 727
) -> np.ndarray:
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
    label: int = -2  # class index, or -2 for clutter/unlabelled buildings
    patch: bool = False
    name: str = ""
    is_building: bool = False
    is_wall: bool = False

    @property
    def depth(self) -> tuple[int, int]:
        # Front corner (i0, j0 + n): lower on screen draws later; then left to right.
        return (self.j0 + self.n - self.i0, self.i0 + self.j0 + self.n)


def _composite(canvas: Image.Image, image: Image.Image, x: int, y: int) -> bool:
    """Alpha-composite `image` with its top left at `(x, y)` on `canvas`, either may hang off the other; return whether any of it landed."""
    if x >= canvas.width or y >= canvas.height or x + image.width <= 0 or y + image.height <= 0:
        return False
    sx, sy = max(0, -x), max(0, -y)
    w, h = (
        min(image.width - sx, canvas.width - max(0, x)),
        min(image.height - sy, canvas.height - max(0, y)),
    )
    canvas.alpha_composite(image, (max(0, x), max(0, y)), (sx, sy, sx + w, sy + h))
    return True


def _corner(i: float, j: float, t: float) -> tuple[float, float]:
    """Return tile corner `(i, j)` relative to the map's centre, at `t` px per tile."""
    return ((i + j - MAP_TILES) * t / 2, (j - i) * _SLOPE * t)


VillageItem = _Item


def composite_rgba(canvas: Image.Image, image: Image.Image, x: int, y: int) -> bool:
    """Alpha-composite ``image`` onto ``canvas`` at ``(x, y)``."""
    return _composite(canvas, image, x, y)


def night_camera(rng: np.random.Generator) -> tuple[float, tuple[float, float]]:
    """Sample both measured zoom bands and the cropped second-stage camera."""
    close = _chance(rng, 0.2)
    t = float(rng.uniform(42, 46) if close else rng.uniform(30.5, 34))
    x = rng.uniform(1110, 1200) if close and _chance(rng, 0.45) else rng.uniform(685, 915)
    return t, (float(x), float(rng.uniform(320, 555)))


def night_ground_centre(centre: tuple[float, float], t: float) -> tuple[float, float]:
    """Both night backdrops put the inner diamond 26 source pixels below the anchor at 56 px/tile."""
    return centre[0], centre[1] - t * 26 / 56


def tile_corner(i: float, j: float, t: float) -> tuple[float, float]:
    """Return tile corner ``(i, j)`` relative to the map centre at ``t`` px per tile."""
    return _corner(i, j, t)


def _chance(rng: np.random.Generator, p: float) -> bool:
    return bool(rng.random() < p)


def chance(rng: np.random.Generator, p: float) -> bool:
    """Return ``True`` with probability ``p``."""
    return _chance(rng, p)


def _default_font(_rng: np.random.Generator, size: int) -> Font:
    """Return Pillow's default font at ``size`` pixels."""
    return ImageFont.load_default(size)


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

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        buildings_dir: str | Path,
        classes: Sequence[Building],
        editor_ground: Image.Image | None = None,
        config: VillageConfig | None = None,
        font: Callable[[np.random.Generator, int], Font] | None = None,
        bubbles: Sequence[Bubble] = (),
        bubbles_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(buildings_dir)
        self.font = font or _default_font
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
        self.night_types: dict[str, list[Building]] = {}
        for b in self.classes:
            types = self.night_types if b.world == "night" else self.types
            types.setdefault(b.name, []).append(b)
        for levels in (*self.types.values(), *self.night_types.values()):
            levels.sort(key=lambda b: b.levels[0])
        self.names = {b.index: b.name for b in self.classes}
        self._cache: dict[str, _Picture] = {}
        pics = manifest["images"]
        self.walls, self.obstacles, self.tombstones, self.decorations = self._world_assets(
            pics, "day"
        )
        self.night_walls, self.night_obstacles, _, self.night_decorations = self._world_assets(
            pics, "night"
        )
        self.label_night = bool(self.night_types)
        if not self.label_night:
            self.night_types = self._night_building_groups(pics)
        self.grounds = self._grounds([p for p in pics if p["kind"] == "ground"], world="day")
        night_grounds = self._grounds([p for p in pics if p["kind"] == "ground"], world="night")
        self.has_night = bool(night_grounds or self.night_types)
        self.night_grounds = night_grounds
        if self.label_night and not (night_grounds and self.night_walls):
            raise ValueError("Labelled builder bases require night ground and walls.")
        self.bubbles = list(bubbles)
        self.bubbles_dir = Path(bubbles_dir) if bubbles_dir else None
        self._bubble_cache: dict[str, Image.Image] = {}
        self._world_bubbles: dict[str, dict[str, Bubble]] = {"day": {}, "night": {}}
        self._world_overlays: dict[str, list[dict[str, Any]]] = {"day": [], "night": []}
        for bub in self.bubbles:
            self._world_bubbles[bub.world][bub.raw_id] = bub
        if self.bubbles_dir is not None and (self.bubbles_dir / "manifest.json").is_file():
            bm = json.loads((self.bubbles_dir / "manifest.json").read_text(encoding="utf-8"))
            for entry in bm.get("bubbles", ()):
                if entry.get("kind") in _OVERLAY_BUBBLES:
                    worlds = ("day", "night") if entry["world"] == "shared" else (entry["world"],)
                    for w in worlds:
                        self._world_overlays[w].append(entry)

    @staticmethod
    def _world_assets(
        pics: list[dict[str, Any]], world: str
    ) -> tuple[
        dict[tuple[int, int], dict[str, dict[str, Any]]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
    ]:
        walls: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
        for p in pics:
            if p["world"] == world and p["kind"] == "wall":
                walls.setdefault(tuple(p["levels"]), {})[p["variant"]] = p
        obstacles = [p for p in pics if p["world"] == world and p["kind"] == "obstacle"]
        tombstones = [p for p in obstacles if "TombStone" in p["name"]]
        decorations = [p for p in pics if p["world"] == world and p["kind"] == "decoration"]
        return walls, obstacles, tombstones, decorations

    @staticmethod
    def _night_building_groups(pics: list[dict[str, Any]]) -> dict[str, list[Building]]:
        by_cls: dict[str, Building] = {}
        for pic in pics:
            if pic["world"] != "night" or pic["kind"] != "building":
                continue
            b = by_cls.get(pic["class_id"])
            if b is None:
                b = by_cls[pic["class_id"]] = Building(
                    index=-2,
                    class_id=pic["class_id"],
                    name=pic["name"],
                    en=pic["en"] or pic["name"],
                    zh=pic["zh"],
                    world="night",
                    kind="building",
                    levels=list(pic["levels"]),
                    footprint=list(pic["footprint"]),
                )
            b.pictures.append(pic)
        grouped: dict[str, list[Building]] = {}
        for b in by_cls.values():
            grouped.setdefault(b.name, []).append(b)
        for levels in grouped.values():
            levels.sort(key=lambda b: b.levels[0])
        return grouped

    # Pictures.

    def _picture(self, pic: dict[str, Any]) -> _Picture:
        """Load a manifest picture at `REF_TILE` px per tile, with its anchor and opaque box."""
        cached = self._cache.get(pic["file"])
        if cached is not None:
            return cached
        with Image.open(self.root / pic["file"]) as im:
            raw = np.asarray(im.convert("RGBA"))
        cleaned = _clean_additive_black_mattes(raw)
        image = Image.fromarray(cleaned, "RGBA") if cleaned is not raw else im.convert("RGBA")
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

    def _grounds(
        self, pics: list[dict[str, Any]], world: str = "day"
    ) -> list[list[tuple[Image.Image, tuple[float, float]]]]:
        """Load the village grounds as layers to stack, each with the point that sits on the map's centre.

        A ground whose middle is transparent (the scenery around the lawn) is centred on that hole; any other on its anchor.
        """
        world_pics = [p for p in pics if p["world"] == world]
        layers: dict[str, list[tuple[Image.Image, tuple[float, float]]]] = {}
        for p in world_pics:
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
                layers.setdefault(p["name"], []).append((
                    image,
                    (ax * self.scale, ay * self.scale),
                ))
        return list(layers.values())

    # Layout.

    def night_layout(
        self, rng: np.random.Generator, q: float
    ) -> tuple[list[_Item], list[_Item], list[_Item]]:
        """Place the builder base on the central 34 tiles of the renderer's 50-tile canvas."""
        free = np.zeros((MAP_TILES, MAP_TILES), dtype=bool)
        free[NIGHT_INSET:-NIGHT_INSET, NIGHT_INSET:-NIGHT_INSET] = True
        roster = self._roster(rng, q, _chance(rng, self.config.p_mixed_levels), world="night")
        if _chance(rng, self.config.p_packed):
            buildings, cells = self._packed(free, rng, roster, world="night", inset=NIGHT_INSET)
            walls = self._walls(free, rng, q, cells, world="night")
        else:
            buildings = self._buildings(free, rng, roster)
            walls = self._walls(free, rng, q, world="night")
        clutter = self._clutter(free, rng, world="night")
        return buildings, walls, clutter

    def _place(
        self, free: np.ndarray, n: int, rng: np.random.Generator, compact: bool, tries: int = 40
    ) -> tuple[int, int] | None:
        """Find a free `n` x `n` spot inside the buildable square, near the centre for compact bases."""
        span = BUILD_HI - BUILD_LO - n
        for _ in range(tries):
            if compact:
                i0, j0 = (
                    int(np.clip(rng.normal(span / 2, span / 4.5), 0, span)) for _ in range(2)
                )
            else:
                i0, j0 = (int(rng.integers(0, span + 1)) for _ in range(2))
            i0 += BUILD_LO
            j0 += BUILD_LO
            if free[i0 : i0 + n, j0 : j0 + n].all():
                free[i0 : i0 + n, j0 : j0 + n] = False
                return i0, j0
        return None

    def _roster(
        self, rng: np.random.Generator, q: float, mixed: bool, world: str = "day"
    ) -> list[Building]:
        """Pick a base's buildings: about as many of each type as real bases hold, each at the base's level `q` in [0, 1] or, for a mixed base, at any level; the largest first."""
        fill = rng.uniform(*self.config.fill)
        types = self.night_types if world == "night" else self.types
        names = []
        for name in types:
            typical = _TYPICAL.get(name, 2 if "Defense" in name or "Cannon" in name else 1)
            names += [name] * int(rng.binomial(max(1, round(typical)), fill * min(1.0, typical)))
        looks = [n for n in names if n in _TOWN_HALL_LOOKS]
        if looks:
            # A base has one Town Hall, in one look.
            names = [n for n in names if n != "Town Hall" and n not in _TOWN_HALL_LOOKS] + looks[
                :1
            ]
        picked = [
            self._level(names[int(k)], q, rng, mixed, types) for k in rng.permutation(len(names))
        ]
        return sorted(picked, key=lambda b: -b.footprint[0])

    def _item(self, b: Building, spot: tuple[int, int], rng: np.random.Generator) -> _Item:
        pic = self._picture(b.pictures[int(rng.integers(len(b.pictures)))])
        return _Item(
            pic,
            spot[0],
            spot[1],
            int(b.footprint[0]),
            b.index,
            _chance(rng, self.config.p_patch),
            name=b.name,
            is_building=True,
        )

    def _buildings(
        self, free: np.ndarray, rng: np.random.Generator, roster: list[Building]
    ) -> list[_Item]:
        """Scatter a base's buildings over the buildable square, or around its middle for a compact base."""
        compact = _chance(rng, self.config.p_compact)
        items = []
        for b in roster:
            spot = self._place(free, int(b.footprint[0]), rng, compact)
            if spot is not None:
                items.append(self._item(b, spot, rng))
        return items

    def _level(
        self,
        name: str,
        q: float,
        rng: np.random.Generator,
        mixed: bool,
        types: dict[str, list[Building]] | None = None,
    ) -> Building:
        """Pick the class of a building type at the base's level `q` in [0, 1], or at any level for a mixed base."""
        levels = (types or self.types)[name]
        if mixed:
            return levels[int(rng.integers(len(levels)))]
        k = q * (len(levels) - 1) + rng.normal(0, self.config.level_spread * len(levels))
        return levels[int(np.clip(round(k), 0, len(levels) - 1))]

    def _packed(
        self,
        free: np.ndarray,
        rng: np.random.Generator,
        roster: list[Building],
        world: str = "day",
        inset: int = BUILD_LO,
    ) -> tuple[list[_Item], set[tuple[int, int]]]:
        """Lay a base the way players build one: walls around and across a square, its buildings packed inside, gravestones between them.

        Returns:
            The buildings and gravestones, and the wall cells.
        """
        cfg = self.config
        # The square fits its buildings at the density real bases are packed to.
        area = sum(int(b.footprint[0]) ** 2 for b in roster)
        s = round(np.sqrt(area / rng.uniform(*cfg.density))) + 2
        span = MAP_TILES - 2 * inset
        s = int(np.clip(s, cfg.base_size[0], min(cfg.base_size[1], span)))
        ai, aj = (int(rng.integers(inset, MAP_TILES - inset - s + 1)) for _ in range(2))
        cells: set[tuple[int, int]] = set()
        if _chance(rng, cfg.p_perimeter):
            for a in range(s):
                cells |= {(ai + a, aj), (ai + a, aj + s - 1), (ai, aj + a), (ai + s - 1, aj + a)}
        for axis in range(2):
            for _ in range(int(rng.integers(*cfg.wall_lines))):
                at = int(rng.integers(3, max(4, s - 3)))
                lo = int(rng.integers(0, s // 2))
                hi = int(rng.integers(min(lo + 3, s - 1), s))
                cells |= {
                    (ai + at, aj + b) if axis == 0 else (ai + b, aj + at)
                    for b in range(lo, hi + 1)
                }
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
        if world == "day":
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
        world: str = "day",
    ) -> list[_Item]:
        """Lay wall pieces on `cells`, or on straight runs and rings of free tiles, each piece linked to its neighbours, near the base's level `q`."""
        if cells is None:
            cells = self._wall_cells(free, rng)
        walls = self.night_walls if world == "night" else self.walls
        if not cells or not walls:
            return []
        levels = sorted(walls)
        k = round(q * (len(levels) - 1) + rng.normal(0, 1))
        pieces = walls[levels[int(np.clip(k, 0, len(levels) - 1))]]
        items = []
        for i, j in cells:
            free[i, j] = False
            # `link1` reaches the front-right neighbour (j + 1), `link2` the front-left one (i - 1).
            right, left = (i, j + 1) in cells, (i - 1, j) in cells
            variant = {
                (False, False): "post",
                (True, False): "link1",
                (False, True): "link2",
                (True, True): "link3",
            }[(right, left)]
            pic = pieces.get(variant) or pieces.get("post")
            if pic is not None:
                items.append(_Item(self._picture(pic), i, j, 1, is_wall=True))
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
                run = (
                    [(i + a, j) for a in range(length)]
                    if _chance(rng, 0.5)
                    else [(i, j + a) for a in range(length)]
                )
            for c in run:
                if BUILD_LO <= c[0] < BUILD_HI and BUILD_LO <= c[1] < BUILD_HI and free[c]:
                    cells.add(c)
        return cells

    def _clutter(
        self, free: np.ndarray, rng: np.random.Generator, world: str = "day"
    ) -> list[_Item]:
        """Scatter obstacles, mostly in the outer strip, and decorations on free tiles."""
        cfg = self.config
        items = []
        obstacles = self.night_obstacles if world == "night" else self.obstacles
        decorations = self.night_decorations if world == "night" else self.decorations
        jobs = [(p, True) for p in self._sample(obstacles, cfg.obstacles, rng)]
        jobs += [(p, False) for p in self._sample(decorations, cfg.decorations, rng)]
        for pic, obstacle in jobs:
            n = int(pic["footprint"][0]) if pic.get("footprint") else None
            if n is None:
                with Image.open(self.root / pic["file"]) as im:
                    n = int(np.clip(round(im.width / 56), 1, 4))
            outside = obstacle and _chance(rng, cfg.p_obstacle_outside)
            for _ in range(20):
                i0, j0 = (int(rng.integers(0, MAP_TILES - n + 1)) for _ in range(2))
                inner = (
                    i0 >= BUILD_LO and i0 + n <= BUILD_HI and j0 >= BUILD_LO and j0 + n <= BUILD_HI
                )
                if outside == inner or not free[i0 : i0 + n, j0 : j0 + n].all():
                    continue
                free[i0 : i0 + n, j0 : j0 + n] = False
                items.append(_Item(self._picture(pic), i0, j0, n))
                break
        return items

    @staticmethod
    def _sample(
        pics: list[dict[str, Any]], count: tuple[int, int], rng: np.random.Generator
    ) -> list[dict[str, Any]]:
        if not pics:
            return []
        return [pics[int(k)] for k in rng.integers(0, len(pics), int(rng.integers(*count)))]

    # Drawing.

    def _ground(
        self, rng: np.random.Generator, t: float, centre: tuple[float, float], world: str = "day"
    ) -> Image.Image:
        """Return the ground under the screen at `t` px per tile with the map's centre at `centre`."""
        cfg = self.config
        f = t / REF_TILE
        w, h = round(SCREEN_W / f), round(SCREEN_H / f)
        ox, oy = centre[0] / f, centre[1] / f  # the map's centre on the reference canvas
        canvas = Image.new("RGBA", (w, h), (*tuple(int(c) for c in rng.integers(20, 90, 3)), 255))
        grounds = self.night_grounds if world == "night" and self.night_grounds else self.grounds
        for image, (ax, ay) in grounds[int(rng.integers(len(grounds)))]:
            _composite(canvas, image, round(ox - ax), round(oy - ay))
        ground = canvas.resize((SCREEN_W, SCREEN_H), Image.Resampling.BILINEAR)
        if world == "day" and self.editor_ground is not None and _chance(rng, cfg.p_editor_ground):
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
        *,
        include_walls: bool = False,
    ) -> Image.Image:
        """Draw the ground a battle forbids deploying on: every tile within one of a building, darkened, often as a checkerboard of its tiles, inside a thin red line."""
        cfg = self.config
        taken = np.zeros((MAP_TILES + 2, MAP_TILES + 2), bool)
        for it in items:
            if it.is_building or (include_walls and it.is_wall):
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

    def _badge(
        self, screen: Image.Image, box: tuple[float, float, float, float], rng: np.random.Generator
    ) -> None:
        """Draw a clan's badge, a shield with the clan's level on top, and its name in large outlined letters over a Clan Castle."""
        x1, y1, x2, y2 = box
        w = x2 - x1
        cx, cy = (x1 + x2) / 2, y1 + (y2 - y1) * rng.uniform(0.3, 0.5)
        r = w * rng.uniform(0.22, 0.3)
        draw = ImageDraw.Draw(screen)
        colour = lambda lo, hi: tuple(int(c) for c in rng.integers(lo, hi, 3))  # noqa: E731
        shield = [(-1.0, -0.9), (1.0, -0.9), (1.0, 0.2), (0.0, 1.0), (-1.0, 0.2)]
        draw.polygon(
            [(cx + a * r, cy + b * r) for a, b in shield],
            fill=colour(20, 200),
            outline=colour(150, 255),
            width=max(1, round(r / 6)),
        )
        inner = r * rng.uniform(0.35, 0.6)
        draw.ellipse((cx - inner, cy - inner, cx + inner, cy + inner), fill=colour(40, 255))
        hx, hy, hr = cx, cy - 0.9 * r, r * 0.42
        draw.regular_polygon((hx, hy, hr), 6, fill=colour(20, 90), outline=(230, 230, 240))
        draw.text(
            (hx, hy),
            str(int(rng.integers(1, 40))),
            font=self.font(rng, max(6, round(hr * 1.1))),
            fill="white",
            anchor="mm",
        )
        name = (
            "".join(
                _LETTERS[int(k)] for k in rng.integers(0, len(_LETTERS), int(rng.integers(3, 15)))
            ).strip()
            or "Clan"
        )
        fill = (255, 255, 255) if _chance(rng, 0.7) else (255, 240, 150)
        size = max(7, round(w * rng.uniform(0.26, 0.4)))
        draw.text(
            (cx, cy + 1.25 * r),
            name,
            font=self.font(rng, size),
            fill=fill,
            anchor="mm",
            stroke_width=max(1, size // 8),
            stroke_fill=(30, 25, 30),
        )

    def _bubble_img(self, file: str) -> Image.Image | None:
        if self.bubbles_dir is None:
            return None
        cached = self._bubble_cache.get(file)
        if cached is not None:
            return cached
        path = self.bubbles_dir / file
        if not path.is_file():
            return None
        with Image.open(path) as im:
            out = im.convert("RGBA")
        self._bubble_cache[file] = out
        return out

    def _pick_bubble(
        self, name: str, rng: np.random.Generator, world: str
    ) -> tuple[str, int] | None:
        detectable = self._world_bubbles[world]
        overlays = self._world_overlays[world]
        matched = [detectable[r] for r in _COLLECTOR_BUBBLES.get(name, ()) if r in detectable]
        if matched and _chance(rng, 0.65):
            bub = matched[int(rng.integers(len(matched)))]
            return bub.file, bub.index
        if not _chance(rng, 0.14):
            return None
        general = [
            b
            for k, b in detectable.items()
            if k
            in {"upgrade_available", "generic_claim", "generic_notification", "day_villager_ready"}
        ]
        if overlays and (_chance(rng, 0.45) or not general):
            ov = overlays[int(rng.integers(len(overlays)))]
            return str(ov["file"]), -2
        if general:
            bub = general[int(rng.integers(len(general)))]
            return bub.file, bub.index
        return None

    def _place_bubbles(
        self,
        screen: Image.Image,
        targets: list[tuple[str, tuple[float, float, float, float]]],
        cover: np.ndarray | None,
        rng: np.random.Generator,
        world: str,
    ) -> tuple[list[tuple[float, float, float, float]], list[int]]:
        """Composite matching overhead bubbles and overlays above buildings and return visible bubble boxes."""
        if self.bubbles_dir is None or not targets:
            return [], []
        jobs: list[tuple[str, int, tuple[float, float, float, float]]] = []
        for name, box in targets:
            picked = self._pick_bubble(name, rng, world)
            if picked is not None:
                jobs.append((picked[0], picked[1], box))
        edge_pool = [
            b
            for k, b in self._world_bubbles[world].items()
            if k
            in {
                "boat",
                "day_boat_notice",
                "night_boat_notice",
                "day_capital_resource",
                "day_capital_resource_full",
                "night_cart_attacked",
            }
        ]
        for _ in range(2):
            if edge_pool and _chance(rng, 0.45):
                edge_bub = edge_pool[int(rng.integers(len(edge_pool)))]
                bx = (
                    float(rng.uniform(70, 260))
                    if _chance(rng, 0.5)
                    else float(rng.uniform(1340, 1530))
                )
                by = float(rng.uniform(220, 580))
                jobs.append((edge_bub.file, edge_bub.index, (bx - 20, by, bx + 20, by + 40)))

        used: list[tuple[float, float, float, float]] = []
        boxes: list[tuple[float, float, float, float]] = []
        labels: list[int] = []
        for file, label, (bx1, by1, bx2, _) in jobs:
            im = self._bubble_img(file)
            if im is None:
                continue
            sc = float(rng.uniform(0.86, 1.08))
            bw, bh = max(8, round(im.width * sc)), max(8, round(im.height * sc))
            resized = im.resize((bw, bh), Image.Resampling.BILINEAR)
            cx = (bx1 + bx2) / 2 + float(rng.uniform(-6.0, 6.0))
            x0 = round(cx - bw / 2)
            y0 = round(by1 + float(rng.uniform(-4.0, 0.25 * bh)) - bh)
            dx, dy = max(0, x0), max(0, y0)
            sx, sy = dx - x0, dy - y0
            cw, ch = min(bw - sx, SCREEN_W - dx), min(bh - sy, SCREEN_H - dy)
            if cw < 6 or ch < 6:
                continue
            cand = (float(dx), float(dy), float(dx + cw), float(dy + ch))
            if any(
                abs((cand[0] + cand[2]) - (u[0] + u[2])) < 52
                and abs((cand[1] + cand[3]) - (u[1] + u[3])) < 52
                for u in used
            ):
                continue
            crop = resized.crop((sx, sy, sx + cw, sy + ch))
            alpha_crop = np.asarray(crop)[..., 3] > 128
            whole = max(float((np.asarray(resized)[..., 3] > 128).sum()), 1.0)
            uncovered = float(alpha_crop.sum()) / whole
            if uncovered < self.config.min_partial:
                continue
            screen.paste(crop, (dx, dy), crop)
            used.append(cand)
            if label < 0:
                continue
            shown_mask = (
                alpha_crop if cover is None else (alpha_crop & ~cover[dy : dy + ch, dx : dx + cw])
            )
            seen = float(shown_mask.sum()) / whole
            ys, xs = np.nonzero(shown_mask if seen >= self.config.min_partial else alpha_crop)
            if not len(xs):
                continue
            boxes.append((
                max(cand[0], dx + float(xs.min()) - 1.0),
                max(cand[1], dy + float(ys.min()) - 1.0),
                min(cand[2], dx + float(xs.max()) + 2.0),
                min(cand[3], dy + float(ys.max()) + 2.0),
            ))
            labels.append(label if seen >= self.config.min_visible else -1)
        return boxes, labels

    def _collect_building_boxes(
        self,
        items: list[_Item],
        ids: np.ndarray,
        boxed: list[tuple[int, tuple[float, float, float, float], int]],
        cover: np.ndarray | None,
        f: float,
    ) -> tuple[list[tuple[float, float, float, float]], list[int]]:
        cfg = self.config
        boxes: list[tuple[float, float, float, float]] = []
        labels: list[int] = []
        if not boxed:
            return boxes, labels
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
                if uncovered[k] / whole < cfg.min_partial:
                    continue
                shown_k, label = on_screen, -1
            else:
                shown_k = shown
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
        return boxes, labels

    def render(
        self,
        rng: np.random.Generator,
        buildings: bool = True,
        cover: np.ndarray | None = None,
        world: str = "day",
    ) -> tuple[Image.Image, np.ndarray, np.ndarray]:
        """Draw one village screen.

        Args:
            rng: Source of randomness.
            buildings: Whether to put buildings on it, or only walls and clutter.
            cover: A `(900, 1600)` bool mask of what the caller will draw over the village; a building hidden under it is boxed by what stays visible.
            world: Which village ground and asset set to render (`"day"` or `"night"`).

        Returns:
            The RGB screen, the detectable boxes as `(n, 4)` `x1, y1, x2, y2` screen pixels, and their class indices; -1 marks an object too hidden to charge a detector for.
        """
        cfg = self.config
        labelled = world == "night" and buildings and self.label_night
        if labelled:
            t, centre = night_camera(rng)
            screen = self._ground(rng, t, night_ground_centre(centre, t), world=world)
            structures, walls, clutter = self.night_layout(rng, float(rng.random()))
            items = structures + walls + clutter
        else:
            t = float(rng.uniform(*cfg.tile_px))
            centre = (float(rng.uniform(*cfg.centre_x)), float(rng.uniform(*cfg.centre_y)))
            screen = self._ground(rng, t, centre, world=world)
            free = np.ones((MAP_TILES, MAP_TILES), bool)
            # The base's level, which every building and wall follows.
            q = float(rng.random())
            roster = (
                self._roster(rng, q, _chance(rng, cfg.p_mixed_levels), world=world)
                if buildings
                else []
            )
            if buildings and _chance(rng, cfg.p_packed):
                items, cells = self._packed(free, rng, roster, world=world)
                items += self._walls(free, rng, q, cells, world=world)
            else:
                items = self._buildings(free, rng, roster)
                items += self._walls(free, rng, q, world=world)
            items += self._clutter(free, rng, world=world)
        items.sort(key=lambda it: it.depth)
        if buildings and _chance(rng, 0.5 if labelled else cfg.p_zone):
            screen = self._zone(screen, items, t, centre, rng, include_walls=labelled)

        f = t / REF_TILE
        w, h = round(SCREEN_W / f), round(SCREEN_H / f)
        ox, oy = centre[0] / f, centre[1] / f
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ids = np.zeros((h, w), np.int16)
        patches = ImageDraw.Draw(layer)
        boxed: list[tuple[int, tuple[float, float, float, float], int]] = []
        bubble_targets: list[tuple[str, tuple[float, float, float, float]]] = []
        for k, it in enumerate(items, start=1):
            pic = it.picture
            bx, by = _corner(it.i0 + it.n, it.j0, REF_TILE)
            x, y = round(ox + bx - pic.anchor[0]), round(oy + by - pic.anchor[1])
            if it.patch:
                corners = [
                    _corner(a, b, REF_TILE)
                    for a, b in (
                        (it.i0, it.j0),
                        (it.i0 + it.n, it.j0),
                        (it.i0 + it.n, it.j0 + it.n),
                        (it.i0, it.j0 + it.n),
                    )
                ]
                shade = (
                    *tuple(int(c) for c in rng.integers(40, 110, 3)),
                    int(rng.integers(30, 110)),
                )
                patches.polygon([(ox + cx, oy + cy) for cx, cy in corners], fill=shade)
            if not _composite(layer, pic.image, x, y):
                continue
            x0, y0 = max(0, x), max(0, y)
            m = pic.mask[
                y0 - y : min(h, y + pic.image.height) - y, x0 - x : min(w, x + pic.image.width) - x
            ]
            region = ids[y0 : y0 + m.shape[0], x0 : x0 + m.shape[1]]
            region[m] = k if it.label >= 0 else 0
            if it.is_building and pic.box is not None:
                b = pic.box
                screen_box = ((x + b[0]) * f, (y + b[1]) * f, (x + b[2]) * f, (y + b[3]) * f)
                bubble_targets.append((it.name, screen_box))
            if it.label >= 0 and pic.box is not None:
                b = pic.box
                boxed.append((k, (x + b[0], y + b[1], x + b[2], y + b[3]), it.label))
        layer = layer.resize((SCREEN_W, SCREEN_H), Image.Resampling.BILINEAR)
        screen.paste(layer, (0, 0), layer)
        for _, (x1, y1, x2, y2), label in boxed:
            if (
                world == "day"
                and self.names.get(label) == _CLAN_BADGE
                and _chance(rng, cfg.p_badge)
            ):
                self._badge(screen, (x1 * f, y1 * f, x2 * f, y2 * f), rng)

        boxes, labels = self._collect_building_boxes(items, ids, boxed, cover, f)
        b_boxes, b_labels = self._place_bubbles(screen, bubble_targets, cover, rng, world)
        boxes += b_boxes
        labels += b_labels
        return (screen, np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(labels, np.int64))

    def pick_roster(
        self, rng: np.random.Generator, q: float, mixed: bool, world: str = "day"
    ) -> list[Building]:
        """Select a roster of buildings for a base at level ``q``."""
        return self._roster(rng, q, mixed, world)

    def make_item(self, b: Building, spot: tuple[int, int], rng: np.random.Generator) -> _Item:
        """Instantiate a building ``_Item`` at ``spot``."""
        return self._item(b, spot, rng)

    def place_buildings(
        self, free: np.ndarray, rng: np.random.Generator, roster: list[Building]
    ) -> list[_Item]:
        """Scatter ``roster`` buildings on free buildable tiles."""
        return self._buildings(free, rng, roster)

    def place_packed(
        self,
        free: np.ndarray,
        rng: np.random.Generator,
        roster: list[Building],
        world: str = "day",
    ) -> tuple[list[_Item], set[tuple[int, int]]]:
        """Lay out a packed base with perimeter/interior walls and buildings."""
        return self._packed(free, rng, roster, world)

    def place_walls(
        self,
        free: np.ndarray,
        rng: np.random.Generator,
        q: float,
        cells: set[tuple[int, int]] | None = None,
        world: str = "day",
    ) -> list[_Item]:
        """Place linked wall items on ``cells`` or sampled wall runs."""
        return self._walls(free, rng, q, cells, world)

    def place_clutter(
        self, free: np.ndarray, rng: np.random.Generator, world: str = "day"
    ) -> list[_Item]:
        """Place obstacles and decorations on free tiles."""
        return self._clutter(free, rng, world)

    def render_ground(
        self, rng: np.random.Generator, t: float, centre: tuple[float, float], world: str = "day"
    ) -> Image.Image:
        """Render the 1600x900 ground image for ``t`` px/tile at ``centre``."""
        return self._ground(rng, t, centre, world)

    def draw_badge(
        self, screen: Image.Image, box: tuple[float, float, float, float], rng: np.random.Generator
    ) -> None:
        """Draw a clan badge and name over a Clan Castle box."""
        self._badge(screen, box, rng)

    def draw_bubbles(
        self,
        screen: Image.Image,
        targets: list[tuple[str, tuple[float, float, float, float]]],
        cover: np.ndarray | None,
        rng: np.random.Generator,
        world: str = "day",
    ) -> tuple[list[tuple[float, float, float, float]], list[int]]:
        """Draw overhead collector/marker/overlay bubbles."""
        return self._place_bubbles(screen, targets, cover, rng, world)
