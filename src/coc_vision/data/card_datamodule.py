from __future__ import annotations

from typing import Any
from pathlib import Path
import json
from collections.abc import Sequence

from lightning import LightningDataModule
from torch.utils.data import Dataset, DataLoader

from coc_vision.data.components.synth import CARD_H, CARD_W, SynthConfig
from coc_vision.data.components.units import Unit, load_units
from coc_vision.data.components.eval_guard import refuse_eval
from coc_vision.data.components.card_datasets import RealCards, SyntheticCards


class CardDataModule(LightningDataModule):
    """Synthetic battle cards for training and validation, real battle cards for testing.

    Training and validation draw cards on the fly from the unit icons rendered from the game's files; testing reads the hand-labelled real cards when `cards_dir` holds them and falls back to the synthetic validation set otherwise.

    Args:
        icons_dir: Directory with the icons' `manifest.json`.
        cards_dir: Directory with the real cards (`cards.json`, `truth.json`, `cards/`), or `None`.
        backgrounds_dir: Directory whose PNG pictures fill the area around synthetic cards, or `None` for noise.
        background_box: `(left, top, right, bottom)` cut from each background picture before use.
        max_backgrounds: Most background pictures loaded.
        fonts: Font files or names for counts and levels; Pillow's own font when none load.
        image_size: Network input `(height, width)`.
        train_size: Synthetic cards per training epoch.
        val_per_class: Synthetic validation cards per class.
        batch_size: Total batch size across all devices.
        num_workers: Number of subprocesses for data loading.
        pin_memory: Whether to pin memory in data loaders.
        synth: Overrides of the renderer's probabilities (`SynthConfig` fields).
        seed: Seed of the fixed validation set.
        eval_dir: The test set's folder, which `backgrounds_dir` may not lie in.

    Raises:
        ValueError: If `backgrounds_dir` lies inside `eval_dir`.
    """

    def __init__(
        self,
        icons_dir: str,
        cards_dir: str | None = None,
        backgrounds_dir: str | None = None,
        background_box: Sequence[int] | None = None,
        max_backgrounds: int = 64,
        fonts: Sequence[str] = (),
        image_size: Sequence[int] = (176, 128),
        train_size: int = 32768,
        val_per_class: int = 8,
        batch_size: int = 256,
        num_workers: int = 0,
        pin_memory: bool = False,
        synth: dict[str, Any] | None = None,
        seed: int = 0,
        eval_dir: str | None = None,
    ) -> None:
        super().__init__()
        # Plain types before they are saved: a checkpoint holding OmegaConf containers does not
        # load with `weights_only=True`.
        background_box = tuple(int(v) for v in background_box) if background_box else None
        fonts = tuple(str(f) for f in fonts)
        image_size = (int(image_size[0]), int(image_size[1]))
        synth = {
            str(k): tuple(v) if isinstance(v, Sequence) and not isinstance(v, str) else v
            for k, v in (synth or {}).items()
        }
        self.save_hyperparameters(logger=False)
        self.icons_dir = Path(icons_dir)
        self.cards_dir = Path(cards_dir) if cards_dir else None
        self.backgrounds_dir = Path(backgrounds_dir) if backgrounds_dir else None
        refuse_eval(eval_dir, [self.backgrounds_dir])
        self.background_box = background_box
        self.max_backgrounds = max_backgrounds
        self.fonts = fonts
        self.image_size = image_size
        self.train_size = train_size
        self.val_per_class = val_per_class
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.synth = SynthConfig(**synth)
        self.seed = seed
        self.batch_size_per_device = batch_size
        self.units: list[Unit] = load_units(self.icons_dir)
        self.data_train: Dataset[Any] | None = None
        self.data_val: Dataset[Any] | None = None
        self.data_test: Dataset[Any] | None = None

    @property
    def num_classes(self) -> int:
        """Return the number of unit classes."""
        return len(self.units)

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
                "crop": {"width": CARD_W, "height": CARD_H},
            },
            "classes": [u.to_dict() for u in self.units],
        }

    def _synthetic(self, length: int, seed: int | None) -> SyntheticCards:
        backgrounds: list[Path] = []
        if self.backgrounds_dir is not None and self.backgrounds_dir.is_dir():
            backgrounds = sorted(self.backgrounds_dir.glob("*.png"))[: self.max_backgrounds]
        return SyntheticCards(
            self.units,
            self.icons_dir,
            length=length,
            image_size=self.image_size,
            backgrounds=backgrounds,
            background_box=self.background_box,
            fonts=self.fonts,
            config=self.synth,
            seed=seed,
        )

    def setup(self, stage: str | None = None) -> None:
        """Build the synthetic sets and, when available, the real test set.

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
            self.data_train = self._synthetic(self.train_size, seed=None)
            self.data_val = self._synthetic(self.val_per_class * self.num_classes, seed=self.seed)
            if self.cards_dir is not None and (self.cards_dir / "truth.json").is_file():
                self.data_test = RealCards(self.cards_dir, self.units, self.image_size)
            else:
                self.data_test = self.data_val

    def _loader(self, dataset: Dataset[Any] | None, name: str, shuffle: bool) -> DataLoader[Any]:
        if dataset is None:
            msg = f"CardDataModule.setup() must be called before {name}()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            shuffle=shuffle,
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
        """Create and return the test dataloader: real cards when available.

        Returns:
            The test `DataLoader`.
        """
        return self._loader(self.data_test, "test_dataloader", shuffle=False)

    def predict_dataloader(self) -> DataLoader[Any]:
        """Create and return the prediction dataloader, over the test set.

        Returns:
            The prediction `DataLoader`.
        """
        return self._loader(self.data_test, "predict_dataloader", shuffle=False)
