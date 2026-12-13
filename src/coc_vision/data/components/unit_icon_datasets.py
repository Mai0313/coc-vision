from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from pathlib import Path
from collections import defaultdict

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from coc_vision.data.components.synth import SynthConfig, CardRenderer, degrade
from coc_vision.data.components.screen_synth import (
    BODY_TOP,
    BODY_BOTTOM,
    BODY_HALF_W,
    ScreenConfig,
    ScreenRenderer,
)
from coc_vision.data.components.village_synth import VillageConfig, VillageRenderer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from coc_vision.data.components.units import Unit
    from coc_vision.data.components.village_synth import Bubble, Building

WORLDS = ("day", "night")

# `(image, target, world, meta)`: the target holds `boxes` as `(n, 4)` `x1, y1, x2, y2` in [0, 1] of the screen and `labels` as `(n,)` class indices (-1 for a box no prediction is charged for); meta holds the screen's `id`, its original `size`, for files its `path`, and for labelled screens the kind of `screen`, each box's picture `styles` and the `scope` of classes the labels cover (`units` or `buildings`).
Sample = tuple[torch.Tensor, dict[str, torch.Tensor], int, dict[str, Any]]
Batch = tuple[torch.Tensor, list[dict[str, torch.Tensor]], torch.Tensor, list[dict[str, Any]]]


def to_tensor(img: Image.Image, image_size: Sequence[int]) -> torch.Tensor:
    """Resize an RGB picture to `(height, width)` and return it as a float tensor in [0, 1].

    Args:
        img: An RGB picture.
        image_size: Target `(height, width)`.

    Returns:
        A `(3, height, width)` float tensor.
    """
    target_size = (int(image_size[1]), int(image_size[0]))
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    if rgb.size != target_size:
        rgb = rgb.resize(target_size, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(rgb, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255


def collate_screens(samples: Sequence[Sample]) -> Batch:
    """Stack the images and villages of a batch and keep its targets and meta as lists.

    Args:
        samples: Samples of a screen dataset.

    Returns:
        `(images, targets, worlds, metas)`.
    """
    images, targets, worlds, metas = zip(*samples, strict=True)
    return torch.stack(images), list(targets), torch.tensor(worlds), list(metas)


def _target(
    boxes: np.ndarray, labels: np.ndarray, size: tuple[int, int]
) -> dict[str, torch.Tensor]:
    scale = np.asarray([size[0], size[1], size[0], size[1]], np.float32)
    return {
        "boxes": torch.from_numpy(np.asarray(boxes, np.float32).reshape(-1, 4) / scale),
        "labels": torch.as_tensor(labels, dtype=torch.long).reshape(-1),
    }


class SyntheticScreens(Dataset[Sample]):
    """Screens with synthetic unit pictures (a battle card row, or tiles on menus), drawn on the fly.

    Args:
        units: The classes, with the icon files that show each.
        icons_dir: Directory the icon files are relative to.
        length: Number of samples per epoch.
        image_size: Output `(height, width)`.
        backgrounds: Battle screen files whose battlefield fills the screen.
        background_box: `(left, top, right, bottom)` cut from each background before use; keep every unit picture out of it.
        fonts: Font files or names for counts and levels.
        synth: Card renderer probabilities.
        screen: Screen layout probabilities.
        seed: When set, sample `i` is the same picture every time (a fixed validation set).
        augment: Whether to add colour jitter on top of the renderer.
        buildings: The building classes; with `buildings_dir`, the battlefield becomes a synthetic home village whose buildings are boxed.
        buildings_dir: The buildings folder's version directory.
        hud: The HUD real battle screens share (`build_hud`), laid over the village's battle screens.
        editor_ground: The empty layout-editor screen, whose floor some villages stand on.
        village: Village layout ranges and probabilities.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        units: Sequence[Unit],
        icons_dir: str | Path,
        length: int,
        image_size: Sequence[int],
        backgrounds: Sequence[str | Path] = (),
        background_box: tuple[int, ...] | None = None,
        fonts: Sequence[str] = (),
        synth: SynthConfig | None = None,
        screen: ScreenConfig | None = None,
        seed: int | None = None,
        augment: bool = True,
        buildings: Sequence[Building] = (),
        buildings_dir: str | Path | None = None,
        hud: np.ndarray | None = None,
        editor_ground: str | Path | None = None,
        village: VillageConfig | None = None,
        bubbles: Sequence[Bubble] = (),
        bubbles_dir: str | Path | None = None,
    ) -> None:
        self.units = list(units)
        self.icons_dir = Path(icons_dir)
        self.length = int(length)
        self.image_size = tuple(int(s) for s in image_size)
        self.backgrounds = [Path(p) for p in backgrounds]
        self.background_box = background_box
        self.fonts = list(fonts)
        self.synth = synth or SynthConfig()
        self.screen = screen or ScreenConfig()
        self.seed = seed
        self.augment = augment
        self.buildings = list(buildings)
        self.buildings_dir = Path(buildings_dir) if buildings_dir else None
        self.hud = hud
        self.editor_ground = Path(editor_ground) if editor_ground else None
        self.village = village or VillageConfig()
        self.bubbles = list(bubbles)
        self.bubbles_dir = Path(bubbles_dir) if bubbles_dir else None
        self._renderer: ScreenRenderer | None = None
        self._rng: np.random.Generator | None = None
        self._jitter = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.25)

    def __len__(self) -> int:
        """Return the number of samples per epoch."""
        return self.length

    def _setup(self) -> ScreenRenderer:
        # Loaded in each worker on first use, so workers do not receive pictures by pickle.
        if self._renderer is None:
            icons = {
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
            cards = CardRenderer(list(icons.values()), (), self.fonts, self.synth)
            reuse = 0.0 if self.seed is not None else 0.75
            village = None
            if self.buildings and self.buildings_dir is not None:
                editor = None
                if self.editor_ground is not None and self.editor_ground.is_file():
                    with Image.open(self.editor_ground) as im:
                        editor = im.convert("RGBA")
                village = VillageRenderer(
                    self.buildings_dir,
                    self.buildings,
                    editor,
                    self.village,
                    cards.font,
                    bubbles=self.bubbles,
                    bubbles_dir=self.bubbles_dir,
                )
            self._renderer = ScreenRenderer(
                self.units, icons, cards, backgrounds, self.screen, reuse, village, self.hud
            )
        return self._renderer

    def _rng_for(self, index: int) -> np.random.Generator:
        if self.seed is not None:
            return np.random.default_rng([self.seed, index])
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed())
        return self._rng

    def draw(self, index: int) -> tuple[Image.Image, np.ndarray, np.ndarray, str, str]:
        """Draw screen `index` at full size, before any degrading or resizing.

        Args:
            index: Sample index.

        Returns:
            What `ScreenRenderer.render` returns: the 1600x900 RGB screen, its boxes in screen pixels, their class indices, the village and the kind of screen.
        """
        return self._setup().render(self._rng_for(index))

    def __getitem__(self, index: int) -> Sample:
        """Draw screen `index`.

        Args:
            index: Sample index.

        Returns:
            `(image, target, world, meta)`, world being 0 for day and 1 for night.
        """
        rng = self._rng_for(index)
        screen, boxes, labels, world, _ = self._setup().render(rng)
        # Blur, noise and compression at the network's size, where they cost a third as much.
        small = screen.resize((self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR)
        image = to_tensor(degrade(small, rng), self.image_size)
        if self.augment:
            torch.manual_seed(int(rng.integers(2**31)))
            image = self._jitter(image)
        meta = {"id": f"synthetic-{index}", "size": screen.size}
        return image, _target(boxes, labels, screen.size), WORLDS.index(world), meta


class BattleScreens(Dataset[Sample]):
    """Real battle screens with every card on the row labelled by hand.

    A card's box is its body: the crop's centre plus or minus 54 px across and y 743 to 888. A card whose unit is not among the classes keeps its box with label -1, so a prediction on it is neither right nor false. Cards the screen cuts off at an edge are not labelled.

    Args:
        cards_dir: Directory holding `cards.json`, `truth.json` and the screens under `frames/`.
        units: The classes; a label names a unit by its world and English name.
        image_size: Output `(height, width)`.
    """

    def __init__(
        self, cards_dir: str | Path, units: Sequence[Unit], image_size: Sequence[int]
    ) -> None:
        root = Path(cards_dir)
        self.image_size = tuple(int(s) for s in image_size)
        lookup = {(u.world, u.en): u.index for u in units}
        truth: dict[str, str] = json.loads((root / "truth.json").read_text(encoding="utf-8"))
        records: list[dict[str, Any]] = json.loads(
            (root / "cards.json").read_text(encoding="utf-8")
        )
        frames: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in records:
            if rec["card"] in truth:
                frames[rec["frame"]].append(rec)
        self.items: list[tuple[Path, np.ndarray, np.ndarray, str]] = []
        for frame, recs in sorted(frames.items()):
            path = root / "frames" / f"{frame}.png"
            if not path.is_file():
                continue
            boxes = [
                (rec["centre"] - BODY_HALF_W, BODY_TOP, rec["centre"] + BODY_HALF_W, BODY_BOTTOM)
                for rec in recs
            ]
            labels = [lookup.get((rec["world"], truth[rec["card"]]), -1) for rec in recs]
            self.items.append((path, np.asarray(boxes), np.asarray(labels), recs[0]["world"]))

    def __len__(self) -> int:
        """Return the number of labelled screens."""
        return len(self.items)

    def __getitem__(self, index: int) -> Sample:
        """Load screen `index`.

        Args:
            index: Screen index.

        Returns:
            `(image, target, world, meta)`, world being 0 for day and 1 for night.
        """
        path, boxes, labels, world = self.items[index]
        with Image.open(path) as im:
            size = im.size
            image = to_tensor(im, self.image_size)
        meta = {
            "id": path.stem,
            "size": size,
            "path": str(path),
            "screen": "battle",
            "styles": ["battle"] * len(labels),
            "scope": "units",
        }
        return image, _target(boxes, labels, size), WORLDS.index(world), meta


class LabelledScreens(Dataset[Sample]):
    """Real screens of any kind with every unit picture on them boxed by hand.

    `labels.json` in `exams_dir` lists `screens`, each with its `file` under `frames/`, its kind of `screen` (such as `army` or `donate`), its village (`world`) and its `boxes`: a `box` in the screen's pixels, the `unit`'s English name (for buildings, the class id such as `Cannon_13`), and the picture's `style`. A box whose unit is not among the classes, or is `null`, has label -1, so a prediction on it is neither right nor false.

    Args:
        exams_dir: Directory holding `labels.json` and `frames/`.
        units: The classes; a label names a unit by its world and English name.
        image_size: Output `(height, width)`.
        buildings: The building classes; given, the labels name buildings by class id instead of units.
    """

    def __init__(
        self,
        exams_dir: str | Path,
        units: Sequence[Unit],
        image_size: Sequence[int],
        buildings: Sequence[Building] = (),
    ) -> None:
        root = Path(exams_dir)
        self.image_size = tuple(int(s) for s in image_size)
        self.scope = "buildings" if buildings else "units"
        lookup = (
            {(b.world, b.class_id): b.index for b in buildings}
            if buildings
            else {(u.world, u.en): u.index for u in units}
        )
        listing = json.loads((root / "labels.json").read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = []
        for screen in listing["screens"]:
            boxes = [b["box"] for b in screen["boxes"]]
            labels = [lookup.get((screen["world"], b["unit"]), -1) for b in screen["boxes"]]
            self.items.append({
                "path": root / "frames" / screen["file"],
                "target": lookup[screen["world"], screen["target"]] if screen.get("target") else None,
                "boxes": np.asarray(boxes, np.float32).reshape(-1, 4),
                "labels": np.asarray(labels, np.int64),
                "world": screen["world"],
                "screen": screen["screen"],
                "styles": [b["style"] for b in screen["boxes"]],
            })

    def __len__(self) -> int:
        """Return the number of labelled screens."""
        return len(self.items)

    def __getitem__(self, index: int) -> Sample:
        """Load screen `index`.

        Args:
            index: Screen index.

        Returns:
            `(image, target, world, meta)`, world being 0 for day and 1 for night.
        """
        item = self.items[index]
        with Image.open(item["path"]) as im:
            size = im.size
            image = to_tensor(im, self.image_size)
        meta = {
            "id": item["path"].stem,
            "size": size,
            "path": str(item["path"]),
            "screen": item["screen"],
            "styles": item["styles"],
            "scope": self.scope,
            "target": item["target"],
        }
        target = _target(item["boxes"], item["labels"], size)
        return image, target, WORLDS.index(item["world"]), meta


class ScreenFolder(Dataset[Sample]):
    """Every PNG, JPEG or WebP screen in a folder, for prediction.

    Each screen's village comes from `worlds.tsv` in the folder (file stem, a tab, `day` or `night`) when it lists the screen, and is `default_world` otherwise.

    Args:
        folder: Directory of screens.
        image_size: Output `(height, width)`.
        default_world: Village of the screens `worlds.tsv` does not name.
    """

    def __init__(
        self, folder: str | Path, image_size: Sequence[int], default_world: str = "day"
    ) -> None:
        root = Path(folder)
        self.image_size = tuple(int(s) for s in image_size)
        self.paths = sorted(
            p for p in root.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        )
        self.worlds: dict[str, str] = {}
        listing = root / "worlds.tsv"
        if listing.is_file():
            for line in listing.read_text(encoding="utf-8").splitlines():
                stem, _, world = line.strip().partition("\t")
                if world in WORLDS:
                    self.worlds[stem] = world
        self.default_world = default_world

    def __len__(self) -> int:
        """Return the number of screens."""
        return len(self.paths)

    def __getitem__(self, index: int) -> Sample:
        """Load screen `index`, with no labelled boxes.

        Args:
            index: Screen index.

        Returns:
            `(image, target, world, meta)`, world being 0 for day and 1 for night.
        """
        path = self.paths[index]
        with Image.open(path) as im:
            size = im.size
            image = to_tensor(im, self.image_size)
        world = self.worlds.get(path.stem, self.default_world)
        meta = {"id": path.stem, "size": size, "path": str(path)}
        return image, _target(np.zeros((0, 4)), np.zeros(0), size), WORLDS.index(world), meta
