"""Synthetic village field segmentation renderer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from dataclasses import dataclass

from PIL import Image, ImageDraw
import numpy as np

from coc_vision.data.components.village_synth import (
    BUILD_HI,
    BUILD_LO,
    REF_TILE,
    SCREEN_H,
    SCREEN_W,
    MAP_TILES,
    NIGHT_INSET,
    VillageItem,
    VillageRenderer,
    chance,
    tile_corner,
    composite_rgba,
)
from coc_vision.models.components.field_geometry import (
    MAP_SLOPE,
    HUD_BUTTON_BOXES,
    FieldLattice,
    encode_field_mask,
    render_hud_button_mask,
)

if TYPE_CHECKING:
    from pathlib import Path
    from collections.abc import Sequence

_BAND_TOP = 727
_CLAN_BADGE = "Clan Castle"
_HUD_BUTTON_PROBS: dict[str, float] = {
    "end_battle": 1.0,
    "boost_army": 0.80,
    "boost_hero": 0.65,
    "next_btn": 0.85,
}
_SCENERY_PRESETS: tuple[tuple[tuple[float, float, float], float], ...] = (
    ((1.15, 0.55, 0.45), 0.65),  # volcanic / lava glow
    ((0.95, 1.05, 1.25), 1.20),  # cool bright snow
    ((0.55, 0.85, 0.55), 0.60),  # deep dark forest
    ((1.20, 1.00, 0.70), 0.95),  # warm desert
    ((0.75, 0.55, 1.05), 0.65),  # dim purple night-like
)


@dataclass
class FieldSynthConfig:
    """Configuration ranges and probabilities for synthetic field rendering."""

    tile_px: tuple[float, float] = (23.5, 31.5)
    centre_x: tuple[float, float] = (640.0, 960.0)
    centre_y: tuple[float, float] = (310.0, 560.0)
    mask_size: tuple[int, int] = (288, 512)
    p_compartment: float = 0.55
    p_sparse: float = 0.25
    p_zone: float = 0.50
    p_hud: float = 0.85
    p_scenery_shift: float = 0.85
    p_inner_hole: float = 0.45
    zone_dark: tuple[float, float] = (0.68, 0.96)
    zone_checker: tuple[float, float] = (0.0, 0.14)
    zone_line: tuple[float, float] = (0.30, 0.92)
    band_dark: tuple[float, float] = (0.48, 0.70)
    world: str = "day"


@dataclass
class FieldSample:
    """One rendered synthetic field sample and its ground-truth metadata."""

    image: Image.Image
    mask: np.ndarray
    lattice: FieldLattice
    has_red_line: bool


def _dilate_3x3_grid(grid: np.ndarray) -> np.ndarray:
    """Return 1-tile Chebyshev (3x3) dilation of a ``(50, 50)`` boolean tile grid."""
    padded = np.pad(grid, 1, mode="constant", constant_values=False)
    out = np.zeros_like(grid, dtype=bool)
    for di in range(3):
        for dj in range(3):
            out |= padded[di : di + MAP_TILES, dj : dj + MAP_TILES]
    return out


def _rasterize_tile_grid(
    grid: np.ndarray, lattice: FieldLattice, out_hw: tuple[int, int]
) -> np.ndarray:
    """Rasterize a ``(50, 50)`` boolean tile grid to ``out_hw`` at 1600x900 scale."""
    h, w = out_hw
    xs = (np.arange(w, dtype=np.float64) + 0.5) * (SCREEN_W / w)
    ys = (np.arange(h, dtype=np.float64) + 0.5) * (SCREEN_H / h)
    u = ys[:, None] - MAP_SLOPE * xs[None, :]
    v = ys[:, None] + MAP_SLOPE * xs[None, :]
    fi = np.floor((lattice.u0 - u) / lattice.period).astype(np.int32)
    fj = np.floor((v - lattice.v0) / lattice.period).astype(np.int32)
    inside = (fi >= 0) & (fi < MAP_TILES) & (fj >= 0) & (fj < MAP_TILES)
    mask = np.zeros((h, w), dtype=bool)
    mask[inside] = grid[fi[inside], fj[inside]]
    return mask


def _carve_inner_hole(
    free: np.ndarray, rng: np.random.Generator, hole_size: int
) -> tuple[int, int, int]:
    """Reserve an intentional ``hole_size x hole_size`` open pocket inside the base."""
    lo = BUILD_LO + 8
    hi = BUILD_HI - 8 - hole_size
    if hi <= lo:
        return (BUILD_LO, BUILD_LO, 0)
    hi_i = int(rng.integers(lo, hi + 1))
    hj_j = int(rng.integers(lo, hi + 1))
    free[hi_i : hi_i + hole_size, hj_j : hj_j + hole_size] = False
    return (hi_i, hj_j, hole_size)


def _apply_scenery_diversity(
    ground: Image.Image, lattice: FieldLattice, rng: np.random.Generator, cfg: FieldSynthConfig
) -> Image.Image:
    """Independently vary outer scenery tint and inner lawn contrast."""
    arr = np.asarray(ground, dtype=np.float32).copy()
    inside = lattice.render_diamond_mask((SCREEN_H, SCREEN_W))
    outside = ~inside

    if chance(rng, cfg.p_scenery_shift):
        if chance(rng, 0.7):
            tint, gain = _SCENERY_PRESETS[int(rng.integers(len(_SCENERY_PRESETS)))]
            jitter = rng.uniform(0.85, 1.15, size=3).astype(np.float32)
            scale = np.asarray(tint, dtype=np.float32) * gain * jitter
            arr[outside] = arr[outside] * scale
        else:
            mix = np.eye(3, dtype=np.float32) + rng.normal(0.0, 0.25, (3, 3)).astype(np.float32)
            arr[outside] = (arr[outside] @ mix.T) * float(rng.uniform(0.45, 1.25))

    # Vary inner grass brightness/tint (incl. dark slate/underwater lawns) and tile checker.
    if chance(rng, 0.25):
        lawn_tint = np.asarray([0.55, 0.62, 0.72], dtype=np.float32) * rng.uniform(
            0.85, 1.05, size=3
        ).astype(np.float32)
    else:
        lawn_tint = rng.uniform(0.72, 1.22, size=3).astype(np.float32)
    arr[inside] = arr[inside] * lawn_tint
    if chance(rng, 0.65):
        ys, xs = np.mgrid[0:SCREEN_H, 0:SCREEN_W].astype(np.float32) + 0.5
        fi = np.floor((lattice.u0 - (ys - MAP_SLOPE * xs)) / lattice.period).astype(np.int32)
        fj = np.floor(((ys + MAP_SLOPE * xs) - lattice.v0) / lattice.period).astype(np.int32)
        checker = inside & (((fi + fj) & 1) == 0)
        arr[checker] *= float(rng.uniform(0.92, 1.08))

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _draw_no_deploy_zone(
    screen: Image.Image,
    no_deploy_tiles: np.ndarray,
    lattice: FieldLattice,
    rng: np.random.Generator,
    cfg: FieldSynthConfig,
) -> Image.Image:
    """Render the CoC red no-deploy overlay and boundary stroke for ``no_deploy_tiles``."""
    mask = _rasterize_tile_grid(no_deploy_tiles, lattice, (SCREEN_H, SCREEN_W))
    arr = np.asarray(screen, dtype=np.float32).copy()
    arr[mask] *= float(rng.uniform(*cfg.zone_dark))

    ys, xs = np.mgrid[0:SCREEN_H, 0:SCREEN_W].astype(np.float32) + 0.5
    fi = np.floor((lattice.u0 - (ys - MAP_SLOPE * xs)) / lattice.period).astype(np.int32)
    fj = np.floor(((ys + MAP_SLOPE * xs) - lattice.v0) / lattice.period).astype(np.int32)
    arr[mask & (((fi + fj) & 1) == 0)] *= 1.0 + float(rng.uniform(*cfg.zone_checker))

    edge = np.zeros_like(mask)
    edge[:-1] |= mask[:-1] != mask[1:]
    edge[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    alpha = float(rng.uniform(*cfg.zone_line))
    arr[edge] = (
        arr[edge] * (1.0 - alpha) + np.asarray([210.0, 40.0, 30.0], dtype=np.float32) * alpha
    )
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _sparse_wall_cells(free: np.ndarray, rng: np.random.Generator) -> set[tuple[int, int]]:
    """Generate dense rectangular wall grids and open grass lanes for progress/sparse bases."""
    cells: set[tuple[int, int]] = set()
    n_blocks = int(rng.integers(2, 6))
    for _ in range(n_blocks):
        rows = int(rng.integers(3, 12))
        cols = int(rng.integers(6, 22))
        i0 = int(rng.integers(BUILD_LO, max(BUILD_LO + 1, BUILD_HI - rows)))
        j0 = int(rng.integers(BUILD_LO, max(BUILD_LO + 1, BUILD_HI - cols)))
        row_step = int(rng.choice([1, 2]))
        for di in range(0, rows, row_step):
            for dj in range(cols):
                ci, cj = i0 + di, j0 + dj
                if BUILD_LO <= ci < BUILD_HI and BUILD_LO <= cj < BUILD_HI and free[ci, cj]:
                    cells.add((ci, cj))
    return cells


def _corner_outlier_spots(
    free: np.ndarray, rng: np.random.Generator, roster: Sequence[Any]
) -> tuple[list[tuple[Any, tuple[int, int]]], set[tuple[int, int]]]:
    """Place isolated buildings and small wall clusters near the buildable corners."""
    corners = (
        (BUILD_LO, BUILD_LO),
        (BUILD_LO, BUILD_HI - 6),
        (BUILD_HI - 6, BUILD_LO),
        (BUILD_HI - 6, BUILD_HI - 6),
    )
    placed: list[tuple[Any, tuple[int, int]]] = []
    wall_cells: set[tuple[int, int]] = set()
    for ci, cj in corners:
        if chance(rng, 0.45):
            continue
        for b in roster[: int(rng.integers(1, 4))]:
            n = int(b.footprint[0])
            for _ in range(12):
                i0 = int(np.clip(ci + int(rng.integers(0, 5)), BUILD_LO, BUILD_HI - n))
                j0 = int(np.clip(cj + int(rng.integers(0, 5)), BUILD_LO, BUILD_HI - n))
                if free[i0 : i0 + n, j0 : j0 + n].all():
                    free[i0 : i0 + n, j0 : j0 + n] = False
                    placed.append((b, (i0, j0)))
                    break
        for di in range(int(rng.integers(2, 6))):
            wi = int(np.clip(ci + di, BUILD_LO, BUILD_HI - 1))
            wj = int(np.clip(cj + int(rng.integers(0, 4)), BUILD_LO, BUILD_HI - 1))
            if free[wi, wj]:
                wall_cells.add((wi, wj))
    return placed, wall_cells


class FieldRenderer:
    """Render 1600x900 synthetic village frames with 3-channel field masks."""

    def __init__(
        self,
        village: VillageRenderer,
        config: FieldSynthConfig | None = None,
        hud: np.ndarray | None = None,
        battle_cards: Sequence[Image.Image] = (),
    ) -> None:
        self.village = village
        self.config = config or FieldSynthConfig()
        self.hud_arr = np.asarray(hud, dtype=np.uint8).copy() if hud is not None else None
        self.battle_cards = [c.convert("RGBA") for c in battle_cards]

    def _layout_items(
        self, rng: np.random.Generator, q: float
    ) -> tuple[list[VillageItem], np.ndarray, np.ndarray]:
        """Lay out buildings, walls, and clutter and return exact ``(building_tiles, wall_tiles)``."""
        free = np.ones((MAP_TILES, MAP_TILES), dtype=bool)
        building_tiles = np.zeros((MAP_TILES, MAP_TILES), dtype=bool)
        wall_tiles = np.zeros((MAP_TILES, MAP_TILES), dtype=bool)

        mixed = chance(rng, self.village.config.p_mixed_levels)
        roster = self.village.pick_roster(rng, q, mixed, world="day")
        hole: tuple[int, int, int] = (0, 0, 0)
        mode = float(rng.random())
        items: list[VillageItem] = []
        wall_items: list[VillageItem] = []

        if mode < self.config.p_compartment:
            if chance(rng, self.config.p_inner_hole):
                hole = _carve_inner_hole(free, rng, int(rng.choice([2, 3])))
            b_items, wall_cells = self.village.place_packed(free, rng, roster, world="day")
            items.extend(b_items)
            w_items = self.village.place_walls(free, rng, q, wall_cells, world="day")
            items.extend(w_items)
            wall_items.extend(w_items)
        elif mode < self.config.p_compartment + self.config.p_sparse:
            sparse_roster = roster[: max(1, len(roster) // 3)]
            items.extend(self.village.place_buildings(free, rng, sparse_roster))
            wall_cells = _sparse_wall_cells(free, rng)
            w_items = self.village.place_walls(free, rng, q, wall_cells, world="day")
            items.extend(w_items)
            wall_items.extend(w_items)
        else:
            corner_placed, corner_walls = _corner_outlier_spots(free, rng, roster)
            for b, spot in corner_placed:
                items.append(self.village.make_item(b, spot, rng))
            items.extend(self.village.place_buildings(free, rng, roster[len(corner_placed) :]))
            wall_cells = corner_walls | self._random_wall_run(free, rng)
            w_items = self.village.place_walls(free, rng, q, wall_cells, world="day")
            items.extend(w_items)
            wall_items.extend(w_items)

        # Re-open the reserved inner hole so it stays deployable (no buildings/walls).
        if hole[2] > 0:
            hi, hj, hs = hole
            free[hi : hi + hs, hj : hj + hs] = True

        for it in items:
            if it.is_building:
                building_tiles[it.i0 : it.i0 + it.n, it.j0 : it.j0 + it.n] = True
        for it in wall_items:
            if BUILD_LO <= it.i0 < BUILD_HI and BUILD_LO <= it.j0 < BUILD_HI:
                wall_tiles[it.i0, it.j0] = True

        # Obstacles & decorations stay strictly excluded from building_tiles and wall_tiles.
        items.extend(self.village.place_clutter(free, rng, world="day"))
        items.sort(key=lambda it: it.depth)
        return items, building_tiles, wall_tiles

    @staticmethod
    def _random_wall_run(free: np.ndarray, rng: np.random.Generator) -> set[tuple[int, int]]:
        """Sample a few short wall lines on free buildable tiles."""
        cells: set[tuple[int, int]] = set()
        for _ in range(int(rng.integers(2, 10))):
            i0 = int(rng.integers(BUILD_LO, BUILD_HI))
            j0 = int(rng.integers(BUILD_LO, BUILD_HI))
            length = int(rng.integers(3, 14))
            horiz = chance(rng, 0.5)
            for k in range(length):
                ci = i0 + (k if horiz else 0)
                cj = j0 + (0 if horiz else k)
                if BUILD_LO <= ci < BUILD_HI and BUILD_LO <= cj < BUILD_HI and free[ci, cj]:
                    cells.add((ci, cj))
        return cells

    def _draw_items(
        self,
        screen: Image.Image,
        items: Sequence[VillageItem],
        t: float,
        centre: tuple[float, float],
        rng: np.random.Generator,
    ) -> None:
        """Composite all sorted village items, patches, clan badges, and bubbles."""
        f = t / REF_TILE
        w, h = round(SCREEN_W / f), round(SCREEN_H / f)
        ox, oy = centre[0] / f, centre[1] / f
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        patches = ImageDraw.Draw(layer)
        badges: list[tuple[float, float, float, float]] = []
        bubble_targets: list[tuple[str, tuple[float, float, float, float]]] = []

        for it in items:
            pic = it.picture
            bx, by = tile_corner(it.i0 + it.n, it.j0, REF_TILE)
            x, y = round(ox + bx - pic.anchor[0]), round(oy + by - pic.anchor[1])
            if it.patch:
                corners = [
                    tile_corner(a, b, REF_TILE)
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
            if not composite_rgba(layer, pic.image, x, y):
                continue
            if it.is_building and pic.box is not None:
                b = pic.box
                sbox = ((x + b[0]) * f, (y + b[1]) * f, (x + b[2]) * f, (y + b[3]) * f)
                bubble_targets.append((it.name, sbox))
                if self.village.names.get(it.label) == _CLAN_BADGE:
                    badges.append(sbox)

        layer = layer.resize((SCREEN_W, SCREEN_H), Image.Resampling.BILINEAR)
        screen.paste(layer, (0, 0), layer)
        for box in badges:
            if chance(rng, self.village.config.p_badge):
                self.village.draw_badge(screen, box, rng)
        self.village.draw_bubbles(screen, bubble_targets, None, rng, world=self.config.world)

    def _apply_hud(
        self, screen: Image.Image, rng: np.random.Generator
    ) -> tuple[Image.Image, np.ndarray]:
        """Composite battle card bar and HUD onto ``screen``, returning ``hud_opaque``."""
        arr = np.asarray(screen, dtype=np.float32).copy()
        arr[_BAND_TOP:] *= float(rng.uniform(*self.config.band_dark))
        for row, alpha in enumerate((0.20, 0.28, 0.32), start=_BAND_TOP):
            arr[row] = arr[row] * (1.0 - alpha) + 255.0 * alpha
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

        if self.battle_cards:
            x = int(rng.integers(30, 160))
            n_cards = int(rng.integers(5, 11))
            for _ in range(n_cards):
                if x + 112 >= SCREEN_W - 40:
                    break
                card = self.battle_cards[int(rng.integers(len(self.battle_cards)))]
                out.paste(card, (x, 735), card)
                x += int(rng.integers(118, 132))

        hud_opaque = np.zeros((SCREEN_H, SCREEN_W), dtype=bool)
        hud_opaque[_BAND_TOP:, :] = True
        if self.hud_arr is not None:
            kept_buttons = {name: chance(rng, prob) for name, prob in _HUD_BUTTON_PROBS.items()}
            hud_copy = self.hud_arr.copy()
            active_buttons: dict[str, bool] = {}
            for name, is_kept in kept_buttons.items():
                x0, y0, x1, y1 = HUD_BUTTON_BOXES[name]
                if not is_kept:
                    hud_copy[y0:y1, x0:x1, 3] = 0
                    active_buttons[name] = False
                else:
                    active_buttons[name] = bool((hud_copy[y0:y1, x0:x1, 3] > 128).any())
            hud_img = Image.fromarray(hud_copy, "RGBA")
            out.paste(hud_img, (0, 0), hud_img)
            hud_opaque |= hud_copy[..., 3] > 128
            hud_opaque |= render_hud_button_mask(active_buttons, (SCREEN_H, SCREEN_W))
        return out, hud_opaque

    def render(self, rng: np.random.Generator) -> FieldSample:
        """Render one synthetic 1600x900 village image and its ``(Hm, Wm, 3)`` mask."""
        cfg = self.config
        night = cfg.world == "night"
        if night:
            # Both stages have two zoom bands. Close stage-two openings often lose the right edge.
            close = chance(rng, 0.2)
            t = float(rng.uniform(42, 46) if close else rng.uniform(30.5, 34))
            x = rng.uniform(1110, 1200) if close and chance(rng, 0.45) else rng.uniform(685, 915)
            centre = (float(x), float(rng.uniform(320, 555)))
        else:
            t = float(rng.uniform(*cfg.tile_px))
            centre = (float(rng.uniform(*cfg.centre_x)), float(rng.uniform(*cfg.centre_y)))
        lattice = FieldLattice.from_center(centre[0], centre[1], t * MAP_SLOPE)

        # Both night backdrops put the inner diamond 26 source pixels below the anchor at 56 px/tile.
        ground_centre = (centre[0], centre[1] - t * 26 / 56) if night else centre
        screen = self.village.render_ground(rng, t, ground_centre, world=cfg.world)
        if night:
            buildings, walls, clutter = self.village.night_layout(rng, float(rng.random()))
            items = sorted(buildings + walls + clutter, key=lambda it: it.depth)
            building_tiles = np.zeros((MAP_TILES, MAP_TILES), dtype=bool)
            wall_tiles = np.zeros_like(building_tiles)
            for it in buildings:
                building_tiles[it.i0 : it.i0 + it.n, it.j0 : it.j0 + it.n] = True
            for it in walls:
                wall_tiles[it.i0, it.j0] = True
        else:
            screen = _apply_scenery_diversity(screen, lattice, rng, cfg)
            items, building_tiles, wall_tiles = self._layout_items(rng, float(rng.random()))
        no_deploy_tiles = _dilate_3x3_grid(building_tiles | wall_tiles)

        has_red_line = chance(rng, cfg.p_zone)
        if has_red_line:
            screen = _draw_no_deploy_zone(screen, no_deploy_tiles, lattice, rng, cfg)

        self._draw_items(screen, items, t, centre, rng)

        hud_opaque = np.zeros((SCREEN_H, SCREEN_W), dtype=bool)
        if chance(rng, cfg.p_hud):
            screen, hud_opaque = self._apply_hud(screen, rng)

        hm, wm = cfg.mask_size
        # Only the inner 34-tile ground is measured on night frames. Do not infer legal drops from its edge.
        playable_m = lattice.render_diamond_mask((hm, wm), lo=NIGHT_INSET, hi=MAP_TILES - NIGHT_INSET) if night else lattice.render_diamond_mask((hm, wm))
        no_deploy_m = _rasterize_tile_grid(no_deploy_tiles, lattice, (hm, wm))
        wall_m = _rasterize_tile_grid(wall_tiles, lattice, (hm, wm))

        r_idx = (np.arange(hm) * SCREEN_H) // hm
        c_idx = (np.arange(wm) * SCREEN_W) // wm
        hud_m = hud_opaque[np.ix_(r_idx, c_idx)]
        no_deploy_m &= ~hud_m
        wall_m &= ~hud_m

        mask_rgb = encode_field_mask(playable_m, no_deploy_m, wall_m)
        return FieldSample(image=screen, mask=mask_rgb, lattice=lattice, has_red_line=has_red_line)


def render_preview_sheet(samples: Sequence[FieldSample], out_path: str | Path) -> None:
    """Save a 4x4 grid preview PNG showing RGB inputs and channel overlays."""
    if not samples:
        return
    cols = 4
    rows = (len(samples) + cols - 1) // cols
    cell_w, cell_h = 400, 225
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (16, 16, 16))
    for idx, sample in enumerate(samples):
        r, c = divmod(idx, cols)
        base = np.asarray(
            sample.image.resize((cell_w, cell_h), Image.Resampling.BILINEAR), dtype=np.float32
        )
        m = (
            np.asarray(
                Image.fromarray(sample.mask, "RGB").resize(
                    (cell_w, cell_h), Image.Resampling.NEAREST
                ),
                dtype=np.float32,
            )
            / 255.0
        )
        overlay = base.copy()
        # Tint playable green, no_deploy red, wall cyan.
        overlay[..., 1] = overlay[..., 1] * (1.0 - 0.15 * m[..., 0]) + 255.0 * 0.15 * m[..., 0]
        overlay[..., 0] = overlay[..., 0] * (1.0 - 0.35 * m[..., 1]) + 255.0 * 0.35 * m[..., 1]
        overlay[..., 2] = overlay[..., 2] * (1.0 - 0.45 * m[..., 2]) + 255.0 * 0.45 * m[..., 2]
        tile = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), "RGB")
        sheet.paste(tile, (c * cell_w, r * cell_h))
    sheet.save(out_path)
