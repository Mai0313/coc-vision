"""Draw battle-card-like pictures from a unit's transparent icon.

Geometry and colours were read off real crops (112x153, cut at the card's centre plus or minus 56 px and y 735 to 888 on a 1600x900 battle screen): the card spans x 1 to 110 and y 8 to the crop's bottom, troop and spell cards carry a 29 px header band with the count, and the game scales the icon to the card's width and anchors it to the card's bottom.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import dataclass
import io
import colorsys

from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

CARD_W, CARD_H = 112, 153
ICON_NOMINAL_W = 166  # most icons are 166 px wide; the game draws that width across the card
SS = 2  # supersampling factor of the drawing canvas

RGB = tuple[int, int, int]
Font = ImageFont.FreeTypeFont | ImageFont.ImageFont
_RESAMPLE = (
    Image.Resampling.BILINEAR,
    Image.Resampling.BICUBIC,
    Image.Resampling.LANCZOS,
    Image.Resampling.BOX,
)


@dataclass(frozen=True)
class Style:
    """Colours of one kind of card: the header band, if any, and the body's top and bottom."""

    header: RGB | None
    top: RGB
    bottom: RGB
    glow: RGB | None = None
    gold_frame: bool = False


STYLES: dict[str, Style] = {
    "troop": Style((77, 142, 206), (92, 156, 212), (78, 132, 196)),
    "night": Style((60, 120, 250), (66, 126, 250), (50, 105, 230)),
    "squad": Style((87, 158, 87), (100, 168, 85), (85, 145, 80)),
    "super": Style((200, 70, 60), (210, 82, 66), (160, 40, 40), gold_frame=True),
    "spell": Style((107, 80, 209), (110, 100, 210), (90, 80, 190)),
    "siege": Style(None, (56, 189, 211), (35, 170, 196)),
    "hero": Style(None, (35, 30, 140), (55, 45, 190), glow=(120, 100, 255)),
}


def style_for(kind: str, world: str, name: str) -> list[str]:
    """Return the card styles a unit can be drawn in.

    Args:
        kind: The manifest's kind (`troops`, `spells`, `heroes`, ...).
        world: `day` or `night`.
        name: The manifest's unit name.

    Returns:
        Style names from `STYLES`.
    """
    if kind == "heroes":
        return ["hero"]
    if world == "night":
        return ["night"]
    if kind == "troops":
        return ["squad"] if "Squad" in name else ["troop"]
    return {"super_troops": ["super"], "spells": ["spell"], "siege_machines": ["siege"]}.get(
        kind, ["troop", "spell", "super"]
    )


@dataclass
class SynthConfig:
    """Probabilities and ranges of the card renderer."""

    p_other_style: float = 0.3
    icon_scale: tuple[float, float] = (0.85, 1.15)
    p_zoom: float = 0.15
    p_lift: float = 0.25
    p_header_off: float = 0.08
    p_header_on: float = 0.1
    p_count: float = 0.95
    p_clan_castle: float = 0.1
    p_hp_bar: float = 0.12
    p_level: float = 0.9
    p_equipment_hero: float = 0.8
    p_equipment: float = 0.04
    p_button_hero: float = 0.4
    p_button_night: float = 0.6
    p_button: float = 0.05
    p_exclamation_siege: float = 0.5
    p_exclamation: float = 0.15
    p_grey: float = 0.12


def _px(value: float) -> int:
    """Convert a length in crop pixels to canvas pixels."""
    return round(value * SS)


def _jitter_colour(rgb: RGB, rng: np.random.Generator, hue: float, value: float) -> RGB:
    h, s, v = colorsys.rgb_to_hsv(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255)
    h = (h + rng.uniform(-hue, hue)) % 1.0
    s = float(np.clip(s * rng.uniform(0.8, 1.15), 0, 1))
    v = float(np.clip(v * rng.uniform(1 - value, 1 + value), 0, 1))
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (round(r * 255), round(g * 255), round(b * 255))


def _shade(rgb: RGB, factor: float) -> RGB:
    """Darken (factor below 1) or lighten towards white (factor above 1) a colour."""
    if factor >= 1:
        r, g, b = (c + (255 - c) * (factor - 1) for c in rgb)
    else:
        r, g, b = (c * factor for c in rgb)
    return (round(r), round(g), round(b))


def _gradient(size: tuple[int, int], top: RGB, bottom: RGB) -> Image.Image:
    w, h = size
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    rows = np.asarray(top, np.float32) * (1 - t) + np.asarray(bottom, np.float32) * t
    return Image.fromarray(np.broadcast_to(rows, (h, w, 3)).astype(np.uint8), "RGB")


def _chance(rng: np.random.Generator, p: float) -> bool:
    return bool(rng.random() < p)


class CardRenderer:
    """Render synthetic battle cards for any unit icon.

    Args:
        icons: Every icon the renderer may borrow pictures from for equipment badges.
        backgrounds: Pictures whose random crops fill the crop around the card; noise when empty.
        fonts: Font files or names for counts and levels; Pillow's own font when none load.
        config: Probabilities and ranges.
    """

    def __init__(
        self,
        icons: Sequence[Image.Image],
        backgrounds: Sequence[Image.Image] = (),
        fonts: Sequence[str] = (),
        config: SynthConfig | None = None,
    ) -> None:
        self.icons = list(icons)
        self.backgrounds = list(backgrounds)
        self.config = config or SynthConfig()
        self.font_names = [f for f in fonts if self._loads(f)]
        self._font_cache: dict[tuple[str, int], Font] = {}

    @staticmethod
    def _loads(name: str) -> bool:
        try:
            ImageFont.truetype(name, 10)
        except OSError:
            return False
        return True

    def font(self, rng: np.random.Generator, size: int) -> Font:
        """Return one of the fonts, at random, in `size` pixels."""
        name = self.font_names[int(rng.integers(len(self.font_names)))] if self.font_names else ""
        key = (name, size)
        if key not in self._font_cache:
            self._font_cache[key] = (
                ImageFont.truetype(name, size) if name else ImageFont.load_default(size)
            )
        return self._font_cache[key]

    def _background(self, rng: np.random.Generator, size: tuple[int, int]) -> Image.Image:
        w, h = size
        if self.backgrounds and _chance(rng, 0.85):
            src = self.backgrounds[int(rng.integers(len(self.backgrounds)))]
            cw = min(int(w * rng.uniform(0.5, 2.0)), src.width)
            ch = min(int(h * rng.uniform(0.5, 2.0)), src.height)
            x = int(rng.integers(0, src.width - cw + 1))
            y = int(rng.integers(0, src.height - ch + 1))
            img = src.crop((x, y, x + cw, y + ch)).resize(size, Image.Resampling.BILINEAR)
        else:
            base = rng.integers(0, 256, 3)
            noise = rng.normal(0, rng.uniform(5, 40), (h // 8 + 1, w // 8 + 1, 3))
            arr = np.clip(base + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, "RGB").resize(size, Image.Resampling.BICUBIC)
        dark = rng.uniform(0.3, 0.85)
        return Image.eval(img, lambda c: int(c * dark))

    def render(
        self,
        icon: Image.Image,
        kind: str,
        world: str,
        name: str,
        rng: np.random.Generator,
        background: bool = True,
    ) -> Image.Image:
        """Draw one card for `icon` and return it as a picture of the real crops' size.

        Args:
            icon: The unit's transparent icon.
            kind: The manifest's kind of the unit.
            world: `day` or `night`.
            name: The manifest's unit name.
            rng: Source of randomness.
            background: Whether to fill the crop around the card; without it the picture is transparent there, ready to be laid on a screen.

        Returns:
            An RGB image of `CARD_W` x `CARD_H`, RGBA without `background`.
        """
        cfg = self.config
        styles = style_for(kind, world, name)
        if _chance(rng, cfg.p_other_style):
            style_name = list(STYLES)[int(rng.integers(len(STYLES)))]
        else:
            style_name = styles[int(rng.integers(len(styles)))]
        style = STYLES[style_name]
        hue, value = 0.03, 0.12
        top = _jitter_colour(style.top, rng, hue, value)
        bottom = _jitter_colour(style.bottom, rng, hue, value)

        size = (CARD_W * SS, CARD_H * SS)
        canvas = self._background(rng, size) if background else Image.new("RGBA", size)
        x0 = _px(1 + int(rng.integers(-1, 3)))
        x1 = _px(110 + int(rng.integers(-2, 2)))
        y0 = _px(8 + int(rng.integers(-3, 4)))
        y1 = _px(152 + int(rng.integers(-2, 7)))
        radius = _px(rng.uniform(5, 8))
        cw, ch = x1 - x0, y1 - y0

        card = _gradient((cw, ch), top, bottom).convert("RGBA")
        if style.glow is not None:
            self._glow(card, _jitter_colour(style.glow, rng, hue, value), rng)
        card.alpha_composite(self._place_icon(icon, cw, ch, rng))

        has_header = style.header is not None
        if _chance(rng, cfg.p_header_off if has_header else cfg.p_header_on):
            has_header = not has_header
        draw = ImageDraw.Draw(card)
        header_h = _px(29 * rng.uniform(0.9, 1.1))
        if has_header:
            hc = _jitter_colour(style.header or style.top, rng, hue, value)
            card.paste(_gradient((cw, header_h), _shade(hc, 1.15), hc), (0, 0))
            draw.line([(0, header_h), (cw, header_h)], fill=_shade(hc, 0.7), width=SS)
        self._edges(draw, cw, ch, radius, top, bottom, gold=style.gold_frame)

        if has_header and _chance(rng, cfg.p_count):
            count_left = self._count(draw, rng, world, cw - _px(6), header_h)
            if _chance(rng, cfg.p_clan_castle):
                self._clan_castle(draw, count_left - _px(4), header_h)
        if _chance(rng, cfg.p_hp_bar if world == "night" else cfg.p_hp_bar / 3):
            self._hp_bar(draw, rng, cw, (header_h if has_header else _px(6)) + _px(3))
        if _chance(rng, cfg.p_level):
            self._level(draw, rng, ch)
        p_equipment = cfg.p_equipment_hero if style_name == "hero" else cfg.p_equipment
        if self.icons and _chance(rng, p_equipment):
            self._equipment(card, rng)
        p_button = {"hero": cfg.p_button_hero, "night": cfg.p_button_night}.get(
            style_name, cfg.p_button
        )
        if _chance(rng, p_button):
            self._button(draw, rng, cw, ch)
        if _chance(rng, cfg.p_exclamation_siege if style_name == "siege" else cfg.p_exclamation):
            self._exclamation(draw, rng, cw)

        if _chance(rng, cfg.p_grey):
            k = rng.uniform(0.45, 0.85)
            grey = Image.eval(card.convert("L"), lambda c: int(c * k)).convert("RGBA")
            grey.putalpha(card.getchannel("A"))
            card = grey

        mask = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, cw - 1, ch - 1), radius, fill=255)
        alpha = np.minimum(np.asarray(mask), np.asarray(card.getchannel("A")))
        card.putalpha(Image.fromarray(alpha, "L"))
        if background:
            canvas.paste(card, (x0, y0), card)
        else:
            canvas.alpha_composite(card, (x0, y0))
        return canvas.resize((CARD_W, CARD_H), _RESAMPLE[int(rng.integers(len(_RESAMPLE)))])

    @staticmethod
    def _glow(card: Image.Image, colour: RGB, rng: np.random.Generator) -> None:
        w, h = card.size
        cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.2, 0.6) * h
        yy, xx = np.mgrid[0:h, 0:w]
        d = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)
        a = np.clip(1 - d / rng.uniform(0.4, 0.8), 0, 1)[..., None] * rng.uniform(0.4, 0.9)
        base = np.asarray(card.convert("RGB"), np.float32)
        out = base * (1 - a) + np.asarray(colour, np.float32) * a
        card.paste(Image.fromarray(out.astype(np.uint8), "RGB"))

    def _place_icon(
        self, icon: Image.Image, cw: int, ch: int, rng: np.random.Generator
    ) -> Image.Image:
        cfg = self.config
        scale = cw / ICON_NOMINAL_W * rng.uniform(*cfg.icon_scale)
        if _chance(rng, cfg.p_zoom):
            scale *= rng.uniform(1.15, 1.45)
        w, h = max(1, round(icon.width * scale)), max(1, round(icon.height * scale))
        art = icon.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
        cx = cw / 2 + rng.normal(0, 3 * SS)
        bottom = ch - _px(3) + _px(rng.uniform(-6, 6))
        if _chance(rng, cfg.p_lift):
            bottom -= _px(rng.uniform(5, 30))
        layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        layer.paste(art, (round(cx - w / 2), round(bottom - h)), art)
        return layer

    @staticmethod
    def _edges(
        draw: ImageDraw.ImageDraw, cw: int, ch: int, radius: int, top: RGB, bottom: RGB, gold: bool
    ) -> None:
        draw.rounded_rectangle(
            (SS, SS, cw - 1 - SS, ch - 1 - SS), radius, outline=_shade(top, 1.35), width=SS
        )
        draw.rectangle((0, ch - _px(4), cw, ch), fill=_shade(bottom, 0.72))
        outline = (215, 165, 40) if gold else (8, 12, 20)
        draw.rounded_rectangle(
            (0, 0, cw - 1, ch - 1), radius, outline=outline, width=SS * (2 if gold else 1)
        )

    def _count(
        self,
        draw: ImageDraw.ImageDraw,
        rng: np.random.Generator,
        world: str,
        right: int,
        header_h: int,
    ) -> int:
        n = int(rng.choice([rng.integers(1, 6), rng.integers(1, 15), rng.integers(1, 60)]))
        text = f"{n}x" if (world == "night") ^ _chance(rng, 0.15) else f"x{n}"
        font = self.font(rng, _px(rng.uniform(21, 27)))
        y = header_h - _px(3)
        # Some layouts put the count top-left instead of top-right.
        x, anchor = (_px(8), "ls") if _chance(rng, 0.15) else (right, "rs")
        draw.text(
            (x, y),
            text,
            font=font,
            anchor=anchor,
            fill="white",
            stroke_width=_px(2),
            stroke_fill="black",
        )
        return int(draw.textbbox((x, y), text, font=font, anchor=anchor, stroke_width=_px(2))[0])

    @staticmethod
    def _clan_castle(draw: ImageDraw.ImageDraw, right: int, header_h: int) -> None:
        s = _px(20)
        x1, y1 = right, header_h - _px(4)
        x0, y0 = x1 - s, y1 - s
        mid, q, half = (x0 + x1) // 2, s // 4, s // 2
        edge = (60, 40, 20)
        draw.polygon(
            [(x0, y0 + q), (mid, y0), (x1, y0 + q), (mid, y0 + half)],
            fill=(250, 240, 220),
            outline=edge,
        )
        draw.polygon(
            [(x0, y0 + q), (mid, y0 + half), (mid, y1), (x0, y1 - q)],
            fill=(225, 205, 170),
            outline=edge,
        )
        draw.polygon(
            [(mid, y0 + half), (x1, y0 + q), (x1, y1 - q), (mid, y1)],
            fill=(200, 175, 135),
            outline=edge,
        )

    @staticmethod
    def _hp_bar(draw: ImageDraw.ImageDraw, rng: np.random.Generator, cw: int, y: int) -> None:
        x0, x1 = _px(rng.uniform(14, 24)), cw - _px(rng.uniform(14, 24))
        h = _px(rng.uniform(6, 10))
        frac = rng.uniform(0.05, 1)
        colour = (90, 220, 40) if frac > 0.5 else (240, 200, 40) if frac > 0.25 else (230, 50, 40)
        draw.rounded_rectangle(
            (x0, y, x1, y + h), _px(2), fill=(30, 30, 30), outline=(10, 10, 10), width=SS
        )
        fill_right = x0 + SS + int((x1 - x0 - 2 * SS) * frac)
        draw.rounded_rectangle((x0 + SS, y + SS, fill_right, y + h - SS), SS, fill=colour)

    def _level(self, draw: ImageDraw.ImageDraw, rng: np.random.Generator, ch: int) -> None:
        level = int(rng.choice([rng.integers(1, 10), rng.integers(1, 30), rng.integers(1, 101)]))
        text = str(level)
        h = _px(rng.uniform(27, 33))
        w = h - _px(4) + (len(text) - 1) * _px(10)
        x0 = _px(rng.uniform(4, 7))
        y1 = ch - _px(rng.uniform(4, 8))
        box = (x0, y1 - h, x0 + w, y1)
        if _chance(rng, 0.5):
            draw.rounded_rectangle(
                box, _px(6), fill=(28, 28, 32), outline=(80, 80, 90), width=_px(2)
            )
        else:
            draw.rounded_rectangle(
                box, _px(6), fill=(245, 190, 50), outline=(170, 100, 15), width=_px(2)
            )
            shine = (box[0] + _px(2), box[1] + _px(2), box[2] - _px(2), (box[1] + box[3]) // 2)
            draw.rounded_rectangle(shine, _px(4), fill=(255, 220, 100))
        font = self.font(rng, int(h * 0.72))
        centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        draw.text(
            centre,
            text,
            font=font,
            anchor="mm",
            fill="white",
            stroke_width=_px(2),
            stroke_fill="black",
        )

    def _equipment(self, card: Image.Image, rng: np.random.Generator) -> None:
        s = _px(rng.uniform(36, 43))
        badge = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        ImageDraw.Draw(badge).rounded_rectangle(
            (0, 0, s - 1, s - 1), _px(6), fill=(245, 245, 245), outline=(20, 20, 20), width=SS
        )
        src = self.icons[int(rng.integers(len(self.icons)))].convert("RGBA")
        inner = s - _px(6)
        src = src.resize(
            (inner, max(1, round(src.height * inner / src.width))), Image.Resampling.LANCZOS
        )
        cut = src.crop((0, 0, inner, inner))
        badge.paste(cut, (_px(3), _px(3)), cut)
        card.alpha_composite(badge, (_px(rng.uniform(4, 8)), _px(rng.uniform(6, 12))))

    @staticmethod
    def _button(draw: ImageDraw.ImageDraw, rng: np.random.Generator, cw: int, ch: int) -> None:
        x0 = _px(rng.uniform(42, 50))
        x1 = cw - _px(rng.uniform(3, 7))
        y1 = ch - _px(rng.uniform(4, 8))
        y0 = y1 - _px(rng.uniform(32, 40))
        draw.rounded_rectangle(
            (x0, y0, x1, y1), _px(7), fill=(110, 200, 45), outline=(35, 80, 15), width=_px(2)
        )
        draw.rounded_rectangle(
            (x0 + _px(3), y0 + _px(3), x1 - _px(3), (y0 + y1) // 2), _px(5), fill=(150, 225, 70)
        )
        mx = (x0 + x1) / 2
        ah, aw, cy = (y1 - y0) * 0.7, (mx - x0) * 0.7, (y0 + y1) / 2
        for cx, s, fill in ((x0 + (mx - x0) / 2, 1, (70, 150, 35)), (mx + (x1 - mx) / 2, -1, (90, 170, 255))):
            pts = [
                (cx - aw * 0.25, cy - s * ah / 2),
                (cx + aw * 0.25, cy - s * ah / 2),
                (cx + aw * 0.25, cy),
                (cx + aw / 2, cy),
                (cx, cy + s * ah / 2),
                (cx - aw / 2, cy),
                (cx - aw * 0.25, cy),
            ]
            draw.polygon(pts, fill=fill, outline=(20, 40, 20), width=SS)

    @staticmethod
    def _exclamation(draw: ImageDraw.ImageDraw, rng: np.random.Generator, cw: int) -> None:
        cx = cw / 2 + rng.uniform(-12, 12) * SS
        top = rng.uniform(5, 22) * SS
        bar_h = rng.uniform(42, 56) * SS
        wt, wb = rng.uniform(14, 19) * SS, rng.uniform(9, 13) * SS
        dot_r = rng.uniform(6, 8) * SS
        dot_c = top + bar_h + rng.uniform(5, 8) * SS + dot_r
        for o, fill in ((2.5 * SS, "black"), (0.0, "white")):
            draw.polygon(
                [
                    (cx - wt / 2 - o, top - o),
                    (cx + wt / 2 + o, top - o),
                    (cx + wb / 2 + o, top + bar_h + o),
                    (cx - wb / 2 - o, top + bar_h + o),
                ],
                fill=fill,
            )
            r = dot_r + o
            draw.ellipse((cx - r, dot_c - r, cx + r, dot_c + r), fill=fill)


def degrade(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Blur, add noise and JPEG-compress a rendered card the way screen captures differ.

    Args:
        img: An RGB card picture.
        rng: Source of randomness.

    Returns:
        The degraded RGB picture, same size.
    """
    if _chance(rng, 0.3):
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
    if _chance(rng, 0.25):
        f = rng.uniform(0.55, 0.9)
        small = img.resize(
            (max(8, int(img.width * f)), max(8, int(img.height * f))), Image.Resampling.BILINEAR
        )
        img = small.resize(img.size, Image.Resampling.BILINEAR)
    if _chance(rng, 0.3):
        noise = rng.normal(0, rng.uniform(2, 8), (img.height, img.width, 3))
        arr = np.asarray(img, np.float32) + noise
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    if _chance(rng, 0.5):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(rng.uniform(35, 95)))
        img = Image.open(buf).convert("RGB")
    return img
