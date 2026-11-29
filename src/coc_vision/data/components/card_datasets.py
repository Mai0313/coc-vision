from __future__ import annotations

from typing import TYPE_CHECKING, Any
from pathlib import Path
import json

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from coc_vision.data.components.synth import CardRenderer, SynthConfig, degrade

if TYPE_CHECKING:
    from collections.abc import Sequence

    from coc_vision.data.components.units import Unit

WORLDS = ("day", "night")

Sample = tuple[torch.Tensor, int, int]


def to_tensor(img: Image.Image, image_size: Sequence[int]) -> torch.Tensor:
    """Resize an RGB picture to `(height, width)` and return it as a float tensor in [0, 1].

    Args:
        img: An RGB picture.
        image_size: Target `(height, width)`.

    Returns:
        A `(3, height, width)` float tensor.
    """
    img = img.convert("RGB").resize((int(image_size[1]), int(image_size[0])), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255


class SyntheticCards(Dataset[Sample]):
    """Cards drawn on the fly from the unit icons, every unit equally often.

    Args:
        units: The classes, with the icon files that show each.
        icons_dir: Directory the icon files are relative to.
        length: Number of samples per epoch.
        image_size: Output `(height, width)`.
        backgrounds: Picture files whose crops fill the area around the card.
        background_box: `(left, top, right, bottom)` cut from each background before use.
        fonts: Font files or names for counts and levels.
        config: Renderer probabilities.
        seed: When set, sample `i` is the same picture every time (a fixed validation set).
        augment: Whether to add photometric and geometric jitter on top of the renderer.
    """

    def __init__(
        self,
        units: Sequence[Unit],
        icons_dir: str | Path,
        length: int,
        image_size: Sequence[int],
        backgrounds: Sequence[str | Path] = (),
        background_box: tuple[int, ...] | None = None,
        fonts: Sequence[str] = (),
        config: SynthConfig | None = None,
        seed: int | None = None,
        augment: bool = True,
    ) -> None:
        self.units = list(units)
        self.icons_dir = Path(icons_dir)
        self.length = int(length)
        self.image_size = tuple(int(s) for s in image_size)
        self.backgrounds = [Path(p) for p in backgrounds]
        self.background_box = background_box
        self.fonts = list(fonts)
        self.config = config or SynthConfig()
        self.seed = seed
        self.augment = augment
        self._renderer: CardRenderer | None = None
        self._icons: dict[str, Image.Image] = {}
        self._rng: np.random.Generator | None = None
        self._jitter = v2.Compose([
            v2.RandomAffine(degrees=(-1.5, 1.5), translate=(0.03, 0.02), scale=(0.95, 1.06)),
            v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.3, hue=0.03),
        ])

    def __len__(self) -> int:
        """Return the number of samples per epoch."""
        return self.length

    def _setup(self) -> CardRenderer:
        # Loaded in each worker on first use, so workers do not receive pictures by pickle.
        if self._renderer is None:
            self._icons = {
                f: Image.open(self.icons_dir / f).convert("RGBA")
                for u in self.units
                for f in u.icons
            }
            backgrounds = []
            for p in self.backgrounds:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                if self.background_box is not None:
                    left, top, right, bottom = self.background_box
                    rgb = rgb.crop((left, top, right, bottom))
                backgrounds.append(rgb)
            self._renderer = CardRenderer(
                list(self._icons.values()), backgrounds, self.fonts, self.config
            )
        return self._renderer

    def __getitem__(self, index: int) -> Sample:
        """Draw sample `index`: unit `index % len(units)` in a random card.

        Args:
            index: Sample index.

        Returns:
            `(image, label, world)`, world being 0 for day and 1 for night.
        """
        renderer = self._setup()
        if self.seed is not None:
            rng = np.random.default_rng([self.seed, index])
        else:
            if self._rng is None:
                self._rng = np.random.default_rng(torch.initial_seed())
            rng = self._rng
        unit = self.units[index % len(self.units)]
        icon = self._icons[unit.icons[rng.integers(len(unit.icons))]]
        img = renderer.render(icon, unit.kind, unit.world, unit.name, rng)
        img = degrade(img, rng)
        if self.augment:
            torch.manual_seed(int(rng.integers(2**31)))
            img = self._jitter(img)
        return to_tensor(img, self.image_size), unit.index, WORLDS.index(unit.world)


class RealCards(Dataset[Sample]):
    """Battle cards cut from real screens, labelled by hand.

    Args:
        cards_dir: Directory holding `cards.json`, `truth.json` and the crops under `cards/`.
        units: The classes; a label names a unit by its world and English name.
        image_size: Output `(height, width)`.
    """

    def __init__(self, cards_dir: str | Path, units: Sequence[Unit], image_size: Sequence[int]) -> None:
        root = Path(cards_dir)
        self.image_size = tuple(int(s) for s in image_size)
        lookup = {(u.world, u.en): u.index for u in units}
        truth: dict[str, str] = json.loads((root / "truth.json").read_text(encoding="utf-8"))
        records: list[dict[str, Any]] = json.loads((root / "cards.json").read_text(encoding="utf-8"))
        self.items: list[tuple[Path, int, int, str]] = []
        self.unknown: list[str] = []
        for rec in records:
            card, world = rec["card"], rec["world"]
            en = truth.get(card)
            if en is None:
                continue
            label = lookup.get((world, en))
            if label is None:
                self.unknown.append(card)
                continue
            self.items.append((root / "cards" / f"{card}.png", label, WORLDS.index(world), card))

    def __len__(self) -> int:
        """Return the number of labelled cards."""
        return len(self.items)

    def __getitem__(self, index: int) -> Sample:
        """Load card `index`.

        Args:
            index: Card index.

        Returns:
            `(image, label, world)`, world being 0 for day and 1 for night.
        """
        path, label, world, _ = self.items[index]
        with Image.open(path) as im:
            return to_tensor(im, self.image_size), label, world
