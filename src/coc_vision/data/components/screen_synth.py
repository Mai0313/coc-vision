"""Draw whole screens with unit pictures in the styles the game draws them, and the box and unit of every picture.

Two kinds of screen. A battle screen has the battle card row, whose geometry was read off real 1600x900 screens: card crops are 112x153 at y 735 to 888 with the card's body at the centre plus or minus 54 px and y 743 to 888, cards of one group sit 120 to 121 px apart on the home village and 126 to 127 px apart on the builder base, a wider gap separates the groups (troops, clan castle troops, siege machine, heroes, spells), and from y 727 down the screen is a darkened band under a faint light line. A menu screen has windows and panels holding tiles at any size, in grids, in rows that overlap or alone, the way the army editor, the saved armies, the donation window and chat requests draw units: a synthetic card cut to the tile's shape, with the marks those screens add (a count at the top left, a level badge, an info button, a band with housing space or cost), sometimes greyed out or faded. Decoy tiles with no unit inside and small badges like hero equipment are drawn too and never boxed.

Given a village renderer, the battlefield is a synthetic home village instead of a real screen: a day battle screen shows a village with every building boxed under the HUD real screens share, and the other screens a village with no buildings, so no unboxed building ever reaches the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import dataclass

from PIL import Image, ImageDraw
import numpy as np

from coc_vision.data.components.synth import CARD_H, CARD_W, CardRenderer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from coc_vision.data.components.units import Unit
    from coc_vision.data.components.village_synth import VillageRenderer

SCREEN_W, SCREEN_H = 1600, 900
CROP_TOP = 735
BODY_TOP, BODY_BOTTOM, BODY_HALF_W = 743, 888, 54
BAND_TOP = 727
# Light line over the band's first rows: the share of white blended into each.
_LINE_ALPHA = (0.2, 0.28, 0.32)

# Card groups in the order the row shows them.
_GROUP = {
    "troops": 0,
    "super_troops": 0,
    "event": 0,
    "siege_machines": 2,
    "heroes": 3,
    "spells": 4,
}
_PANELS = ((112, 72, 42), (74, 48, 32), (92, 86, 80), (205, 195, 175), (52, 52, 58), (60, 40, 70))
_BORDERS = ((235, 235, 235), (230, 180, 60), (120, 190, 255), (40, 30, 25))

Boxes = list[tuple[float, float, float, float]]


@dataclass
class ScreenConfig:
    """Probabilities and ranges of the screens."""

    p_menu: float = 0.4
    max_cards: int = 14
    first_centre: tuple[int, int] = (-50, 200)
    group_gap: tuple[int, int] = (5, 24)
    p_odd_pitch: float = 0.1
    p_repeat: float = 0.4
    p_clan_castle: float = 0.3
    p_empty_slots: float = 0.5
    band_dark: tuple[float, float] = (0.5, 0.7)
    min_visible: int = 24
    tile_size: tuple[int, int] = (44, 200)
    max_tiles: int = 36
    p_tall: float = 0.4
    p_overlap: float = 0.12
    p_decoy: float = 0.07
    p_badges: float = 0.06
    p_grey_tile: float = 0.25
    p_faded: float = 0.06
    min_shown: float = 0.35
    p_hud: float = 0.9


def _chance(rng: np.random.Generator, p: float) -> bool:
    return bool(rng.random() < p)


class ScreenRenderer:
    """Render 1600x900 screens with unit pictures, and the box and unit of every picture on them.

    Args:
        units: The classes the pictures are drawn from.
        icons: Every unit's icons, keyed by file name.
        cards: The card renderer.
        backgrounds: Battlefield pictures with no unit picture in them that fill the screen; noise when empty.
        config: Probabilities and ranges.
        reuse: Chance of reusing one of the last three cards drawn for a unit instead of drawing a new one, which makes tile-heavy screens several times cheaper; keep it 0 where a sample must not depend on the ones before it.
        village: Draws the battlefield as a synthetic home village, its buildings boxed on day battle screens, in place of `backgrounds`.
        hud: The HUD real battle screens share, a `(900, 1600, 4)` RGBA array from `build_hud`, laid over day battle screens.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        units: Sequence[Unit],
        icons: dict[str, Image.Image],
        cards: CardRenderer,
        backgrounds: Sequence[Image.Image] = (),
        config: ScreenConfig | None = None,
        reuse: float = 0.0,
        village: VillageRenderer | None = None,
        hud: np.ndarray | None = None,
    ) -> None:
        self.units = {w: [u for u in units if u.world == w] for w in ("day", "night")}
        self.p_night = len(self.units["night"]) / max(1, len(units))
        if village is not None and village.label_night:
            self.p_night = sum(b.world == "night" for b in village.classes) / len(village.classes)
        self.icons = icons
        self.cards = cards
        self.backgrounds = list(backgrounds)
        self.config = config or ScreenConfig()
        self.reuse = reuse
        self._drawn: dict[int, list[Image.Image]] = {}
        self.village = village
        self.hud = Image.fromarray(hud, "RGBA") if hud is not None else None
        # What a day battle screen draws over the village: the card row's band, and the HUD when it is laid.
        self._band = np.zeros((SCREEN_H, SCREEN_W), bool)
        self._band[BAND_TOP:] = True
        self._cover = self._band | (hud[..., 3] > 0) if hud is not None else self._band

    def _crop(self, rng: np.random.Generator, width: int, height: int) -> Image.Image:
        """Return a battlefield crop of the given size, flipped at random; noise without backgrounds."""
        if not self.backgrounds:
            base = rng.integers(0, 256, 3)
            noise = rng.normal(0, rng.uniform(5, 40), (height // 8 + 1, width // 8 + 1, 3))
            arr = np.clip(base + noise, 0, 255).astype(np.uint8)
            return Image.fromarray(arr, "RGB").resize((width, height), Image.Resampling.BICUBIC)
        src = self.backgrounds[int(rng.integers(len(self.backgrounds)))]
        if src.width < width or src.height < height:
            scale = max(width / src.width, height / src.height)
            src = src.resize((round(src.width * scale) + 1, round(src.height * scale) + 1))
        x = int(rng.integers(0, src.width - width + 1))
        y = int(rng.integers(0, src.height - height + 1))
        crop = src.crop((x, y, x + width, y + height))
        return crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if _chance(rng, 0.5) else crop

    def _screen(self, rng: np.random.Generator, world: str) -> Image.Image:
        """Lay battlefield over the whole screen."""
        screen = Image.new("RGB", (SCREEN_W, SCREEN_H))
        screen.paste(self._crop(rng, SCREEN_W, 640), (0, 60))
        screen.paste(self._crop(rng, SCREEN_W, 60), (0, 0))
        screen.paste(self._crop(rng, SCREEN_W, SCREEN_H - 700), (0, 700))
        return self._tint(screen, rng, world)

    @staticmethod
    def _tint(screen: Image.Image, rng: np.random.Generator, world: str) -> Image.Image:
        """Turn most builder base screens night blue."""
        if world == "night" and _chance(rng, 0.7):
            arr = (
                np.asarray(screen, np.float32)
                * np.asarray([0.45, 0.55, 0.85])
                * rng.uniform(0.7, 1.1)
            )
            screen = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        return screen

    def _lay_hud(self, screen: Image.Image, rng: np.random.Generator) -> None:
        """Lay the shared HUD over a village and write what changes from screen to screen: the opponent's name and the loot on offer."""
        assert self.hud is not None
        screen.paste(self.hud, (0, 0), self.hud)
        draw = ImageDraw.Draw(screen)
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        for y, size in ((18, 28), (50, 20)):
            name = "".join(letters[int(k)] for k in rng.integers(0, len(letters), int(rng.integers(3, 13))))
            draw.text((85, y), name, font=self.cards.font(rng, size), fill="white", stroke_width=2, stroke_fill="black")
        for y in (110, 162, 214):
            loot = f"{int(rng.integers(0, 2_000_000)):,}".replace(",", " ")
            draw.text((85, y), loot, font=self.cards.font(rng, 26), fill="white", stroke_width=2, stroke_fill="black")

    def _card(self, unit: Unit, rng: np.random.Generator) -> Image.Image:
        """Draw a card for the unit, or reuse one of the last few drawn for it when `reuse` allows."""
        drawn = self._drawn.setdefault(unit.index, [])
        if drawn and _chance(rng, self.reuse):
            return drawn[int(rng.integers(len(drawn)))]
        icon = self.icons[unit.icons[int(rng.integers(len(unit.icons)))]]
        card = self.cards.render(icon, unit.kind, unit.world, unit.name, rng, background=False)
        if self.reuse:
            if len(drawn) < 3:
                drawn.append(card)
            else:
                drawn[int(rng.integers(len(drawn)))] = card
        return card

    def _pool(self, rng: np.random.Generator, world: str) -> list[Unit]:
        """Return the units a screen draws from: all of its village's, or a few of them repeated."""
        pool = self.units[world]
        if _chance(rng, self.config.p_repeat):
            pool = [pool[int(i)] for i in rng.choice(len(pool), int(rng.integers(1, 4)))]
        return pool

    # The battle card row.

    def _row(self, rng: np.random.Generator, world: str) -> list[tuple[Unit, int]]:
        """Pick the row's units and the screen x of each card's centre."""
        cfg = self.config
        pool = self._pool(rng, world)
        n = int(rng.integers(1, cfg.max_cards + 1))
        units = [pool[int(i)] for i in rng.integers(0, len(pool), n)]
        groups = [_GROUP.get(u.kind, 0) for u in units]
        troops = sum(g == 0 for g in groups)
        if troops > 1 and _chance(rng, cfg.p_clan_castle):
            # The last troops become clan castle troops, a group of their own.
            for i in [i for i, g in enumerate(groups) if g == 0][-int(rng.integers(1, 3)) :]:
                groups[i] = 1
        order = sorted(range(n), key=lambda i: (groups[i], rng.random()))
        pitch = (126, 127) if world == "night" else (120, 121)
        x = int(rng.integers(*cfg.first_centre))
        row = []
        for k, i in enumerate(order):
            if k:
                step = pitch[k % 2] if world == "night" else pitch[int(rng.integers(2))]
                if _chance(rng, cfg.p_odd_pitch):
                    step += int(rng.integers(1, 7))
                if groups[i] != groups[order[k - 1]]:
                    step += int(rng.integers(*cfg.group_gap))
                x += step
            row.append((units[i], x))
        return row

    @staticmethod
    def _empty_slots(screen: Image.Image, rng: np.random.Generator, x: int, step: int) -> None:
        """Draw the dashed outlines the game shows for unused slots after the last card."""
        draw = ImageDraw.Draw(screen)
        colour = tuple(int(c) for c in rng.integers(170, 235, 3))
        for _ in range(int(rng.integers(1, 4))):
            x += step
            left, right = x - BODY_HALF_W, x + BODY_HALF_W
            if left >= SCREEN_W:
                break
            for y0, y1 in ((BODY_TOP, BODY_TOP + 3), (BODY_BOTTOM - 3, BODY_BOTTOM)):
                for dx in range(left, right, 18):
                    draw.rectangle((dx, y0, min(dx + 10, right), y1), fill=colour)
            for x0, x1 in ((left, left + 3), (right - 3, right)):
                for dy in range(BODY_TOP, BODY_BOTTOM, 18):
                    draw.rectangle((x0, dy, x1, min(dy + 10, BODY_BOTTOM)), fill=colour)

    def _battle(
        self, screen: Image.Image, rng: np.random.Generator, world: str
    ) -> tuple[Image.Image, Boxes, list[int]]:
        """Darken the band at the bottom and lay the card row on it."""
        arr = np.asarray(screen.crop((0, BAND_TOP, SCREEN_W, SCREEN_H)), np.float32)
        for i, a in enumerate(_LINE_ALPHA):
            arr[i] = arr[i] * (1 - a) + 255 * a
        arr[len(_LINE_ALPHA) :] *= rng.uniform(*self.config.band_dark)
        screen.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB"), (0, BAND_TOP))
        boxes: Boxes = []
        labels: list[int] = []
        row = self._row(rng, world)
        for unit, x in row:
            left = x - CARD_W // 2
            if left >= SCREEN_W or left + CARD_W <= 0:
                continue
            card = self._card(unit, rng)
            visible = card.crop((max(0, -left), 0, min(CARD_W, SCREEN_W - left), card.height))
            screen.paste(visible, (max(0, left), CROP_TOP), visible)
            x1, x2 = max(0, x - BODY_HALF_W), min(SCREEN_W, x + BODY_HALF_W)
            if x2 - x1 >= self.config.min_visible:
                boxes.append((x1, BODY_TOP, x2, BODY_BOTTOM))
                labels.append(unit.index)
        if _chance(rng, self.config.p_empty_slots):
            self._empty_slots(screen, rng, row[-1][1], 127 if world == "night" else 121)
        return screen, boxes, labels

    # Menu screens.

    def _decoy_card(self, rng: np.random.Generator) -> Image.Image:
        """Return a card-sized picture with no unit in it, for tiles that must not be boxed."""
        card = self._crop(rng, CARD_W, CARD_H).convert("RGBA")
        if _chance(rng, 0.5):
            colour = tuple(int(c) for c in rng.integers(40, 230, 3))
            card = Image.blend(
                card, Image.new("RGBA", card.size, (*colour, 255)), rng.uniform(0.2, 0.7)
            )
        return card

    def _tile(self, card: Image.Image, w: int, h: int, rng: np.random.Generator) -> Image.Image:
        """Cut a card to a `w` x `h` tile and add the marks menu screens draw on unit tiles."""
        cfg = self.config
        ch = min(CARD_H - 3, round((CARD_W - 2) * h / w))
        tile = card.crop((1, CARD_H - 1 - ch, CARD_W - 1, CARD_H - 1)).resize(
            (w, h), Image.Resampling.BILINEAR
        )
        tile = Image.alpha_composite(
            Image.new("RGBA", tile.size, (*_PANELS[int(rng.integers(len(_PANELS)))], 255)), tile
        )
        draw = ImageDraw.Draw(tile)
        stroke = max(1, w // 40)
        if _chance(rng, 0.5):
            font = self.cards.font(rng, max(8, round(w * rng.uniform(0.17, 0.25))))
            draw.text(
                (w * 0.05, h * 0.02),
                f"x{int(rng.integers(1, 60))}",
                font=font,
                fill="white",
                stroke_width=stroke,
                stroke_fill="black",
            )
        if _chance(rng, 0.25):
            s = round(w * 0.18)
            box = (w - s - w * 0.05, h * 0.04, w - w * 0.05, h * 0.04 + s)
            draw.rounded_rectangle(
                box, s // 4, fill=(40, 120, 230), outline=(240, 240, 255), width=stroke
            )
            draw.text(
                ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                "i",
                font=self.cards.font(rng, max(6, round(s * 0.8))),
                fill="white",
                anchor="mm",
            )
        if _chance(rng, 0.25):
            band = round(h * rng.uniform(0.15, 0.22))
            draw.rectangle(
                (0, h - band, w, h), fill=tuple(int(c) for c in rng.integers(20, 90, 3))
            )
            font = self.cards.font(rng, max(7, round(band * 0.8)))
            text = str(int(rng.choice([rng.integers(1, 60), rng.integers(100, 30000)])))
            draw.text(
                (w / 2, h - band / 2),
                text,
                font=font,
                fill="white",
                anchor="mm",
                stroke_width=stroke,
                stroke_fill="black",
            )
        if _chance(rng, 0.2):
            s = round(w * rng.uniform(0.18, 0.26))
            x0, y0 = round(w * 0.05), round(h * rng.choice([0.05, 0.4, 0.7]))
            fill = (245, 190, 50) if _chance(rng, 0.4) else (28, 28, 32)
            draw.rounded_rectangle(
                (x0, y0, x0 + s, y0 + s), s // 4, fill=fill, outline=(90, 90, 90), width=stroke
            )
            draw.text(
                (x0 + s / 2, y0 + s / 2),
                str(int(rng.integers(1, 100))),
                font=self.cards.font(rng, max(6, round(s * 0.7))),
                fill="white",
                anchor="mm",
                stroke_width=stroke,
                stroke_fill="black",
            )
        if _chance(rng, cfg.p_grey_tile):
            k = rng.uniform(0.75, 1.2)
            tile = Image.eval(tile.convert("L"), lambda c: min(255, int(c * k))).convert("RGBA")
        if _chance(rng, 0.5):
            colour = _BORDERS[int(rng.integers(len(_BORDERS)))]
            ImageDraw.Draw(tile).rounded_rectangle(
                (0, 0, w - 1, h - 1), max(2, w // 12), outline=colour, width=max(1, w // 30)
            )
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), max(2, w // 12), fill=255)
        if _chance(rng, cfg.p_faded):
            mask = Image.eval(mask, lambda c: int(c * rng.uniform(0.3, 0.6)))
        tile.putalpha(mask)
        return tile

    def _panel(
        self, screen: Image.Image, rect: tuple[int, int, int, int], rng: np.random.Generator
    ) -> None:
        """Draw a window or panel: a textured rounded rectangle with a border."""
        x0, y0, x1, y1 = (
            max(0, rect[0]),
            max(0, rect[1]),
            min(SCREEN_W, rect[2]),
            min(SCREEN_H, rect[3]),
        )
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        colour = np.asarray(_PANELS[int(rng.integers(len(_PANELS)))], np.float32) * rng.uniform(
            0.75, 1.2
        )
        noise = rng.normal(0, rng.uniform(2, 14), ((y1 - y0) // 16 + 1, (x1 - x0) // 16 + 1, 1))
        arr = np.clip(colour + noise, 0, 255).astype(np.uint8)
        fill = Image.fromarray(arr, "RGB").resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
        mask = Image.new("L", fill.size, 0)
        radius = int(rng.integers(4, 24))
        ImageDraw.Draw(mask).rounded_rectangle(
            (0, 0, fill.width - 1, fill.height - 1), radius, fill=255
        )
        screen.paste(fill, (x0, y0), mask)
        if _chance(rng, 0.6):
            border = tuple(int(c) for c in colour * rng.uniform(0.4, 1.4))
            ImageDraw.Draw(screen).rounded_rectangle(
                (x0, y0, x1 - 1, y1 - 1), radius, outline=border, width=int(rng.integers(1, 5))
            )

    def _place(
        self,
        screen: Image.Image,
        tile: Image.Image,
        x: int,
        y: int,
        shown: tuple[int, int, int, int],
    ) -> tuple[float, float, float, float] | None:
        """Paste the part of a tile at `(x, y)` that `shown` and the screen leave visible, and return its box if enough of the tile shows."""
        x1, y1 = max(0, x, shown[0]), max(0, y, shown[1])
        x2, y2 = min(SCREEN_W, x + tile.width, shown[2]), min(SCREEN_H, y + tile.height, shown[3])
        if x2 <= x1 or y2 <= y1:
            return None
        part = tile.crop((x1 - x, y1 - y, x2 - x, y2 - y))
        screen.paste(part, (x1, y1), part)
        least = self.config.min_shown
        if x2 - x1 < least * tile.width or y2 - y1 < least * tile.height:
            return None
        return (x1, y1, x2, y2)

    def _group(
        self,
        screen: Image.Image,
        rng: np.random.Generator,
        pool: list[Unit],
        area: tuple[int, int, int, int],
        budget: int,
    ) -> tuple[Boxes, list[int], int]:
        """Lay a grid, or a row of overlapping tiles, into `area`; return the boxes, units and the height used."""
        cfg = self.config
        x0, y0, x1, y1 = area
        w = int(np.exp(rng.uniform(np.log(cfg.tile_size[0]), np.log(cfg.tile_size[1]))))
        h = round(w * rng.uniform(1.05, 1.45)) if _chance(rng, cfg.p_tall) else w
        overlap = _chance(rng, cfg.p_overlap)
        gap = round(w * (rng.uniform(-0.35, -0.1) if overlap else rng.uniform(0.02, 0.2)))
        rows = 1 if overlap else int(rng.integers(1, 4))
        rows = max(1, min(rows, (y1 - y0) // (h + max(gap, 0))))
        cols = max(1, (x1 - x0) // (w + gap))
        if _chance(rng, 0.25):
            cols += 1  # runs past the area's edge, as a scrolled list does
        cols = min(cols, max(1, budget // rows))
        if (y1 - y0) < h // 2:
            return [], [], 0
        if _chance(rng, 0.7):
            pad = round(w * 0.1)
            self._panel(
                screen,
                (x0 - pad, y0 - pad, x0 + cols * (w + gap) + pad, y0 + rows * (h + gap) + pad),
                rng,
            )
        shown = (0, 0, SCREEN_W, SCREEN_H) if _chance(rng, 0.5) else (0, 0, x1, SCREEN_H)
        boxes: Boxes = []
        labels: list[int] = []
        for r in range(rows):
            for c in range(cols):
                x, y = x0 + c * (w + gap), y0 + r * (h + gap)
                kind = rng.random()
                if kind < cfg.p_decoy:
                    screen.paste(
                        tile := self._tile(self._decoy_card(rng), w, h, rng), (x, y), tile
                    )
                    continue
                if kind < cfg.p_decoy + cfg.p_badges:
                    # Small badges, like a hero's equipment and pet, beside a tile.
                    s = max(12, round(w * rng.uniform(0.38, 0.5)))
                    for k in range(int(rng.integers(1, 5))):
                        badge = self._tile(self._decoy_card(rng), s, s, rng)
                        screen.paste(badge, (x + (k % 2) * (s + 2), y + (k // 2) * (s + 2)), badge)
                    continue
                unit = pool[int(rng.integers(len(pool)))]
                tile = self._tile(self._card(unit, rng), w, h, rng)
                right = shown[2] if not overlap or c == cols - 1 else x + w + gap
                box = self._place(screen, tile, x, y, (shown[0], shown[1], right, shown[3]))
                if box is not None:
                    boxes.append(box)
                    labels.append(unit.index)
        return boxes, labels, rows * (h + max(gap, 0))

    def _menu(
        self, screen: Image.Image, rng: np.random.Generator, world: str
    ) -> tuple[Image.Image, Boxes, list[int]]:
        """Darken the battlefield, open a window and lay groups of tiles on it."""
        cfg = self.config
        dark = rng.uniform(0.3, 0.9)
        screen = Image.eval(screen, lambda c: int(c * dark))
        if _chance(rng, 0.8):
            self._panel(
                screen,
                (
                    int(rng.integers(0, 40)),
                    int(rng.integers(0, 70)),
                    SCREEN_W - int(rng.integers(0, 40)),
                    SCREEN_H - int(rng.integers(0, 50)),
                ),
                rng,
            )
        pool = self._pool(rng, world)
        boxes: Boxes = []
        labels: list[int] = []
        y = int(rng.integers(20, 200))
        budget = cfg.max_tiles
        while y < SCREEN_H - 60 and budget > 0:
            split = _chance(rng, 0.4)
            edges = sorted(rng.integers(0, SCREEN_W, 1).tolist()) if split else []
            spans = list(zip([0, *edges], [*edges, SCREEN_W], strict=True))
            used = 0
            for left, right in spans:
                x = left + int(rng.integers(10, 120))
                if right - x < cfg.tile_size[0]:
                    continue
                found, units, height = self._group(
                    screen, rng, pool, (x, y, right - int(rng.integers(0, 60)), SCREEN_H), budget
                )
                boxes += found
                labels += units
                budget -= len(found)
                used = max(used, height)
            y += used + int(rng.integers(30, 140))
            if not used:
                break
        return screen, boxes, labels

    def render(
        self, rng: np.random.Generator
    ) -> tuple[Image.Image, np.ndarray, np.ndarray, str, str]:
        """Draw one screen.

        Args:
            rng: Source of randomness.

        Returns:
            The RGB screen, the unit pictures' boxes as `(n, 4)` `x1, y1, x2, y2` screen pixels, their unit indices, the village (`day` or `night`), and the kind of screen (`battle` or `menu`).
        """
        world = "night" if _chance(rng, self.p_night) and self.units["night"] else "day"
        menu = _chance(rng, self.config.p_menu)
        found = np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
        if self.village is None:
            screen = self._screen(rng, world)
        elif not menu:
            if world == "day":
                hud = self.hud is not None and _chance(rng, self.config.p_hud)
                screen, *found = self.village.render(rng, cover=self._cover if hud else self._band)
                if hud:
                    self._lay_hud(screen, rng)
            else:
                has_night = self.village.has_night
                screen, *found = self.village.render(
                    rng,
                    buildings=has_night,
                    cover=self._band,
                    world="night",
                )
                if not has_night:
                    screen = self._tint(screen, rng, world)
        else:
            screen = self._tint(
                self.village.render(rng, buildings=False, world=world)[0], rng, world
            )
        if menu:
            screen, boxes, labels = self._menu(screen, rng, world)
        else:
            screen, boxes, labels = self._battle(screen, rng, world)
        return (
            screen,
            np.concatenate([found[0], np.asarray(boxes, np.float32).reshape(-1, 4)]),
            np.concatenate([found[1], np.asarray(labels, np.int64)]),
            world,
            "menu" if menu else "battle",
        )
