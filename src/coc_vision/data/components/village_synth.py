"""Draw home villages from the buildings folder: the ground, a dense base of buildings on the tile lattice, walls and clutter, with the box and class of every building.

The geometry is the README's Village Map Geometry: the map is 50 x 50 tiles whose two directions run at slope 0.75, buildings stand inside the 44-tile square between lines 3 and 47, a picture's `anchor` sits on its footprint's back (top) corner, pictures draw at `px per tile / tile_units` and back to front by the footprint's front corner. Tile corner `(i, j)` counts `i` toward the map's top corner and `j` toward its bottom corner from the left corner `(0, 0)`.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from pathlib import Path
from dataclasses import field, dataclass

from PIL import Image, ImageDraw
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

SCREEN_W, SCREEN_H = 1600, 900
MAP_TILES = 50
BUILD_LO, BUILD_HI = 3, 47
# Pictures are kept at this many px per tile and the village is drawn at it, then scaled to the screen's tile size once.
REF_TILE = 30.0
# A tile is 0.75 of its width tall, so a corner moves (t / 2, 0.375 t) per step.
_SLOPE = 0.375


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
    buildings: tuple[int, int] = (40, 120)
    p_compact: float = 0.5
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
    ) -> None:
        self.root = Path(buildings_dir)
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
        self.by_size: dict[int, list[Building]] = {}
        for b in self.classes:
            self.by_size.setdefault(int(b.footprint[0]), []).append(b)
        self._cache: dict[str, _Picture] = {}
        pics = manifest["images"]
        self.walls: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
        for p in pics:
            if p["world"] == "day" and p["kind"] == "wall":
                self.walls.setdefault(tuple(p["levels"]), {})[p["variant"]] = p
        self.obstacles = [p for p in pics if p["world"] == "day" and p["kind"] == "obstacle"]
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

    def _buildings(self, free: np.ndarray, rng: np.random.Generator) -> list[_Item]:
        cfg = self.config
        compact = _chance(rng, cfg.p_compact)
        items = []
        sizes = sorted(self.by_size)
        weights = np.asarray([len(self.by_size[s]) for s in sizes], np.float64)
        weights /= weights.sum()
        for _ in range(int(rng.integers(*cfg.buildings))):
            n = sizes[int(rng.choice(len(sizes), p=weights))]
            spot = self._place(free, n, rng, compact)
            if spot is None:
                continue
            b = self.by_size[n][int(rng.integers(len(self.by_size[n])))]
            pic = self._picture(b.pictures[int(rng.integers(len(b.pictures)))])
            items.append(_Item(pic, spot[0], spot[1], n, b.index, _chance(rng, cfg.p_patch)))
        return items

    def _walls(self, free: np.ndarray, rng: np.random.Generator) -> list[_Item]:
        """Lay straight wall runs and rings on free tiles, each piece linked to its neighbours."""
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
        if not cells or not self.walls:
            return []
        levels = list(self.walls)
        pieces = self.walls[levels[int(rng.integers(len(levels)))]]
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
        items = self._buildings(free, rng) if buildings else []
        items += self._walls(free, rng) + self._clutter(free, rng)
        items.sort(key=lambda it: it.depth)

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
