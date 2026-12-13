from __future__ import annotations

import json
from typing import Any, Literal
from pathlib import Path
from collections.abc import Sequence

from lightning import LightningDataModule
import numpy as np
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from coc_vision.data.components.synth import SynthConfig
from coc_vision.data.components.units import Unit, load_units
from coc_vision.data.components.eval_guard import refuse_eval, refuse_night_exams
from coc_vision.data.components.screen_synth import SCREEN_H, SCREEN_W, ScreenConfig
from coc_vision.data.components.village_synth import (
    Bubble,
    Building,
    VillageConfig,
    build_hud,
    load_bubbles,
    load_buildings,
)
from coc_vision.data.components.unit_icon_datasets import (
    ScreenFolder,
    BattleScreens,
    LabelledScreens,
    SyntheticScreens,
    collate_screens,
)


# Most real screens the HUD is cut from.
_MAX_HUD_FRAMES = 48


def _plain(values: dict[str, Any] | None) -> dict[str, Any]:
    # Plain types before they are saved: a checkpoint holding OmegaConf containers does not load
    # with `weights_only=True`.
    return {
        str(k): tuple(v) if isinstance(v, Sequence) and not isinstance(v, str) else v
        for k, v in (values or {}).items()
    }


class UnitIconDataModule(LightningDataModule):
    """Synthetic screens with unit pictures, and optionally village buildings, for training and validation; real labelled screens for testing.

    Training and validation draw whole screens with synthetic unit pictures (a battle card row, or tiles on menus) over real battlefield. Given `buildings_dir`, the battlefield is a synthetic home village instead and every home village building is a class after the units: day battle screens box each building with its class, under the HUD cut from `hud_dirs`. Testing reads the real battle screens whose cards were labelled by hand (`battle_dir`), the real screens of other kinds whose unit pictures were boxed by hand (`exams_dir`) and the real village screens whose buildings were boxed (`building_exams_dir`), whichever exist, and falls back to the synthetic validation set when none does. Prediction reads every screen in `predict_dir`.

    Args:
        icons_dir: Directory with the icons' `manifest.json`.
        battle_dir: Directory with the labelled battle screens (`cards.json`, `truth.json`, `frames/`), or `None`.
        exams_dir: Directory with other labelled screens (`labels.json`, `frames/`), or `None`.
        backgrounds_dir: Directory whose PNG screens lend their battlefield to the synthetic ones, or `None` for noise. Keep the test screens out of it.
        background_box: `(left, top, right, bottom)` cut from each background screen before use; keep every unit picture out of it.
        max_backgrounds: Most background pictures loaded.
        fonts: Font files or names for counts and levels; Pillow's own font when none load.
        image_size: Network input `(height, width)`.
        train_size: Synthetic screens per training epoch.
        val_size: Synthetic validation screens.
        batch_size: Total batch size across all devices.
        num_workers: Number of subprocesses for data loading.
        pin_memory: Whether to pin memory in data loaders.
        synth: Overrides of the card renderer's probabilities (`SynthConfig` fields).
        screen: Overrides of the screen layout's probabilities (`ScreenConfig` fields).
        seed: Seed of the fixed validation set.
        predict_dir: Directory of screens to predict on, or `None` for the test set.
        default_world: Village of the prediction screens its `worlds.tsv` does not name.
        buildings_dir: The buildings folder's version directory, or `None` for units only.
        building_exams_dir: Directory with labelled village screens (`labels.json`, `frames/`), or `None`.
        hud_dirs: Directories of real day battle or scout screens of different villages the HUD is cut from; the building exams' screens and the night screens a `worlds.tsv` names are left out.
        editor_ground: The empty layout-editor screen some villages stand on, or `None`.
        village: Overrides of the village layout's ranges (`VillageConfig` fields).
        eval_dir: The test set's folder, which `backgrounds_dir`, `hud_dirs`, `editor_ground` and `bubbles_dir` may not lie in.
        night_buildings: Append builder base building classes after all existing classes.
        bubbles_dir: Optional directory of extracted overhead bubble indicators (`manifest.json`), or `None`.

    Raises:
        ValueError: If one of them lies inside `eval_dir`.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        icons_dir: str,
        battle_dir: str | None = None,
        exams_dir: str | None = None,
        backgrounds_dir: str | None = None,
        background_box: Sequence[int] | None = None,
        max_backgrounds: int = 64,
        fonts: Sequence[str] = (),
        image_size: Sequence[int] = (576, 1024),
        train_size: int = 16384,
        val_size: int = 512,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
        synth: dict[str, Any] | None = None,
        screen: dict[str, Any] | None = None,
        seed: int = 0,
        predict_dir: str | None = None,
        default_world: str = "day",
        buildings_dir: str | None = None,
        building_exams_dir: str | None = None,
        hud_dirs: Sequence[str] = (),
        editor_ground: str | None = None,
        village: dict[str, Any] | None = None,
        eval_dir: str | None = None,
        bubbles_dir: str | None = None,
        night_buildings: bool = False,
    ) -> None:
        super().__init__()
        background_box = tuple(int(v) for v in background_box) if background_box else None
        fonts = tuple(str(f) for f in fonts)
        image_size = (int(image_size[0]), int(image_size[1]))
        hud_dirs = tuple(str(d) for d in hud_dirs)
        synth, screen, village = _plain(synth), _plain(screen), _plain(village)
        self.save_hyperparameters(logger=False)
        self.icons_dir = Path(icons_dir)
        self.battle_dir = Path(battle_dir) if battle_dir else None
        self.exams_dir = Path(exams_dir) if exams_dir else None
        self.backgrounds_dir = Path(backgrounds_dir) if backgrounds_dir else None
        self.background_box = background_box
        self.max_backgrounds = max_backgrounds
        self.fonts = fonts
        self.image_size = image_size
        self.train_size = train_size
        self.val_size = val_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.synth = SynthConfig(**synth)
        self.screen = ScreenConfig(**screen)
        self.seed = seed
        self.predict_dir = Path(predict_dir) if predict_dir else None
        self.default_world = default_world
        self.buildings_dir = Path(buildings_dir) if buildings_dir else None
        self.building_exams_dir = Path(building_exams_dir) if building_exams_dir else None
        self.hud_dirs = [Path(d) for d in hud_dirs]
        self.eval_dir = Path(eval_dir) if eval_dir else None
        self.editor_ground = editor_ground
        self.bubbles_dir = Path(bubbles_dir) if bubbles_dir else None
        refuse_eval(
            eval_dir, [self.backgrounds_dir, *self.hud_dirs, editor_ground, self.bubbles_dir]
        )
        self.village = VillageConfig(**village)
        self.batch_size_per_device = batch_size
        self.units: list[Unit] = load_units(self.icons_dir)
        self.buildings: list[Building] = (
            load_buildings(self.buildings_dir, first_index=len(self.units))
            if self.buildings_dir is not None
            else []
        )
        self.bubbles: list[Bubble] = (
            load_bubbles(
                self.bubbles_dir, first_index=len(self.units) + len(self.buildings)
            )
            if self.bubbles_dir is not None
            else []
        )
        if night_buildings:
            if self.buildings_dir is None:
                raise ValueError("night_buildings requires buildings_dir")
            night = load_buildings(self.buildings_dir, first_index=self.num_classes, world="night")
            if not night:
                raise ValueError("No builder base building classes in the manifest.")
            self.buildings.extend(night)
        self.data_train: Dataset[Any] | None = None
        self.data_val: Dataset[Any] | None = None
        self.data_test: Dataset[Any] | None = None
        self.data_predict: Dataset[Any] | None = None
        self._hud = None

    @property
    def num_classes(self) -> int:
        """Return the number of classes: the units, then the buildings, then optional bubbles."""
        return len(self.units) + len(self.buildings) + len(self.bubbles)

    @property
    def labels(self) -> dict[str, Any]:
        """Return the label map that travels with the model.

        Returns:
            The game version, the input the network expects, and one entry per class.
        """
        manifest = json.loads((self.icons_dir / "manifest.json").read_text(encoding="utf-8"))
        return {
            "game_version": manifest.get("game_version"),
            "input": {
                "layout": "NCHW",
                "channels": "RGB",
                "range": [0.0, 1.0],
                "height": self.image_size[0],
                "width": self.image_size[1],
                "frame": {"width": SCREEN_W, "height": SCREEN_H},
            },
            "classes": sorted(
                [u.to_dict() for u in self.units]
                + [b.to_dict() for b in self.buildings]
                + [bub.to_dict() for bub in self.bubbles],
                key=lambda entry: entry["index"],
            ),
        }

    def _hud_frames(self) -> list[Path]:
        """Return the real day screens the HUD is cut from, none of them a building exam."""
        exams: set[str] = set()
        if self.building_exams_dir is not None and (self.building_exams_dir / "labels.json").is_file():
            listing = json.loads((self.building_exams_dir / "labels.json").read_text(encoding="utf-8"))
            exams = {Path(s["file"]).stem for s in listing["screens"]}
        frames: dict[str, Path] = {}
        for folder in self.hud_dirs:
            night: set[str] = set()
            if (folder / "worlds.tsv").is_file():
                for line in (folder / "worlds.tsv").read_text(encoding="utf-8").splitlines():
                    stem, _, world = line.strip().partition("\t")
                    if world == "night":
                        night.add(stem)
            for p in sorted(folder.glob("*.png")) if folder.is_dir() else []:
                if p.stem not in exams and p.stem not in night:
                    frames.setdefault(p.stem, p)
        refuse_night_exams(self.eval_dir, frames.values())
        return list(frames.values())

    def hud_frames(self) -> list[Path]:
        """Return the real screens the HUD is cut from, or none when too few exist to cut it.

        Returns:
            The frames, empty when there are no buildings or fewer than eight frames, since fewer leave pieces of their villages in the HUD; at most `_MAX_HUD_FRAMES`, spread evenly over them, since the median of every frame of a growing folder costs gigabytes and changes nothing.
        """
        frames = self._hud_frames() if self.buildings else []
        if len(frames) > _MAX_HUD_FRAMES:
            step = (len(frames) - 1) / (_MAX_HUD_FRAMES - 1)
            frames = [frames[round(k * step)] for k in range(_MAX_HUD_FRAMES)]
        return frames if len(frames) >= 8 else []

    def synthetic(
        self, length: int, seed: int | None, hud: np.ndarray | None | Literal["build"] = "build"
    ) -> SyntheticScreens:
        """Return synthetic screens drawn from this module's art and settings.

        Args:
            length: Number of screens.
            seed: When set, screen `i` is the same picture every time and is not colour-jittered; `None` draws new screens with jitter.
            hud: The HUD to lay over day battle screens, `None` for none, or `"build"` to cut it from `hud_dirs` once.

        Returns:
            The screens.
        """
        if isinstance(hud, str):
            if self._hud is None and (frames := self.hud_frames()):
                self._hud = build_hud(frames)
            hud = self._hud
        backgrounds: list[Path] = []
        if self.backgrounds_dir is not None and self.backgrounds_dir.is_dir():
            backgrounds = sorted(self.backgrounds_dir.glob("*.png"))[: self.max_backgrounds]
            refuse_night_exams(self.eval_dir, backgrounds)
        return SyntheticScreens(
            self.units,
            self.icons_dir,
            length=length,
            image_size=self.image_size,
            backgrounds=backgrounds,
            background_box=self.background_box,
            fonts=self.fonts,
            synth=self.synth,
            screen=self.screen,
            seed=seed,
            augment=seed is None,
            buildings=self.buildings,
            buildings_dir=self.buildings_dir,
            hud=hud,
            editor_ground=self.editor_ground,
            village=self.village,
            bubbles=self.bubbles,
            bubbles_dir=self.bubbles_dir,
        )

    def _exam_datasets(self) -> list[Dataset[Any]]:
        """Return the configured real-screen exam datasets that exist on disk."""
        exams: list[Dataset[Any]] = []
        if self.battle_dir is not None and (self.battle_dir / "truth.json").is_file():
            exams.append(BattleScreens(self.battle_dir, self.units, self.image_size))
        if self.exams_dir is not None and (self.exams_dir / "labels.json").is_file():
            exams.append(LabelledScreens(self.exams_dir, self.units, self.image_size))
        if (
            self.buildings
            and self.building_exams_dir is not None
            and (self.building_exams_dir / "labels.json").is_file()
        ):
            exams.append(
                LabelledScreens(
                    self.building_exams_dir, self.units, self.image_size, self.buildings
                )
            )
        return exams

    def setup(self, stage: str | None = None) -> None:
        """Build the synthetic sets, the real test set when available, and the prediction set.

        Args:
            stage: Lightning stage (`"fit"`, `"validate"`, `"test"`, or `"predict"`).

        Raises:
            RuntimeError: If `batch_size` is not divisible by `trainer.world_size`.
        """
        if self.trainer is not None:
            if self.batch_size % self.trainer.world_size != 0:
                msg = (
                    f"Batch size ({self.batch_size}) is not divisible by "
                    f"the number of devices ({self.trainer.world_size})."
                )
                raise RuntimeError(msg)
            self.batch_size_per_device = self.batch_size // self.trainer.world_size
        if self.data_train is None:
            self.data_train = self.synthetic(self.train_size, seed=None)
            self.data_val = self.synthetic(self.val_size, seed=self.seed)
            exams = self._exam_datasets()
            self.data_test = ConcatDataset(exams) if exams else self.data_val
        # Only prediction reads `predict_dir`, so a machine without it can still train and test.
        if stage == "predict" and self.data_predict is None:
            self.data_predict = (
                ScreenFolder(self.predict_dir, self.image_size, self.default_world)
                if self.predict_dir is not None
                else self.data_test
            )

    def _loader(self, dataset: Dataset[Any] | None, name: str, shuffle: bool) -> DataLoader[Any]:
        if dataset is None:
            msg = f"UnitIconDataModule.setup() must be called before {name}()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            shuffle=shuffle,
            collate_fn=collate_screens,
        )

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the training dataloader.

        Returns:
            The training `DataLoader`.
        """
        return self._loader(self.data_train, "train_dataloader", shuffle=True)

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        Returns:
            The validation `DataLoader`.
        """
        return self._loader(self.data_val, "val_dataloader", shuffle=False)

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader: the labelled real screens when available.

        Returns:
            The test `DataLoader`.
        """
        return self._loader(self.data_test, "test_dataloader", shuffle=False)

    def predict_dataloader(self) -> DataLoader[Any]:
        """Create and return the prediction dataloader.

        Returns:
            The prediction `DataLoader`.
        """
        return self._loader(self.data_predict, "predict_dataloader", shuffle=False)
