from __future__ import annotations

from typing import TYPE_CHECKING, Any
from pathlib import Path

from torch.utils.data import DataLoader, ConcatDataset

from coc_vision.data.unit_icon_datamodule import UnitIconDataModule
from coc_vision.utils.priority import lower_priority
from coc_vision.data.components.screen_files import ScreenFiles, MixedBatches
from coc_vision.data.components.unit_icon_datasets import collate_screens

if TYPE_CHECKING:
    from collections.abc import Sequence


class ScreenFileDataModule(UnitIconDataModule):
    """Training and validation that only read labelled screens from files, never drawing one.

    Training reads the synthetic sets `synthetic` writes and, given `real_dir`, real screens labelled by `pseudo_label`, `real_share` of every batch from them; boxes with no class (the real screens' uncertain detections and card row) teach nothing either way. Each training screen is degraded and colour-jittered as it loads, and a real one also zoomed into by up to `real_zoom`. Validation reads `val_dir`, labelled real screens scored on buildings only. No folder under `exams_dir` is read: the exams are scored apart, by `evaluate` with `data=village`.

    The classes and label map come from the icons and buildings, as for `UnitIconDataModule`.

    Args:
        icons_dir: Directory with the icons' `manifest.json`.
        buildings_dir: The buildings folder's version directory.
        synthetic_dirs: Synthetic set folders (`labels.json`, `frames/`).
        val_dir: Labelled real screens for choosing the checkpoint.
        real_dir: Labelled real screens to train on, or `None` for synthetic screens only.
        real_share: Share of each training batch from `real_dir`.
        real_zoom: Largest zoom of the random crop of a real training screen.
        exams_dir: The exams folder, which no other folder may lie in.
        image_size: Network input `(height, width)`.
        batch_size: Screens per batch; training runs on one device.
        num_workers: Loader worker processes, each below normal priority.
        pin_memory: Whether to pin memory in data loaders.

    Raises:
        ValueError: If a folder lies inside `exams_dir`.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        icons_dir: str,
        buildings_dir: str,
        synthetic_dirs: Sequence[str],
        val_dir: str,
        real_dir: str | None = None,
        real_share: float = 0.3,
        real_zoom: float = 1.25,
        exams_dir: str | None = None,
        image_size: Sequence[int] = (576, 1024),
        batch_size: int = 32,
        num_workers: int = 6,
        pin_memory: bool = False,
    ) -> None:
        # Plain types before the hyperparameters are saved: a checkpoint holding OmegaConf containers does not load with `weights_only=True`.
        synthetic_dirs = [str(d) for d in synthetic_dirs]
        image_size = (int(image_size[0]), int(image_size[1]))
        super().__init__(
            icons_dir,
            image_size=image_size,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            buildings_dir=buildings_dir,
        )
        self.synthetic_dirs = [Path(d) for d in synthetic_dirs]
        self.val_dir = Path(val_dir)
        self.real_dir = Path(real_dir) if real_dir else None
        self.real_share = real_share
        self.real_zoom = real_zoom
        if exams_dir is not None:
            exams = Path(exams_dir).resolve()
            inside = [
                str(d)
                for d in [*self.synthetic_dirs, self.val_dir, self.real_dir]
                if d is not None and d.resolve().is_relative_to(exams)
            ]
            if inside:
                msg = f"The exams are never trained on or used to choose a checkpoint: {inside}"
                raise ValueError(msg)
        self._sampler: MixedBatches | None = None

    def setup(self, stage: str | None = None) -> None:
        """Read the training and validation folders' labels.

        Args:
            stage: Lightning stage (`"fit"`, `"validate"`, `"test"`, or `"predict"`).

        Raises:
            RuntimeError: If training runs on more than one device, which the batch mixing does not split.
        """
        if self.trainer is not None and self.trainer.world_size > 1:
            msg = "ScreenFileDataModule trains on one device only."
            raise RuntimeError(msg)
        if self.data_train is not None:
            return
        classes = self.labels["classes"]
        synthetic = ConcatDataset([
            ScreenFiles(d, classes, self.image_size, augment=True) for d in self.synthetic_dirs
        ])
        parts: list[Any] = [synthetic]
        if self.real_dir is not None:
            parts.append(
                ScreenFiles(
                    self.real_dir, classes, self.image_size, augment=True, zoom=self.real_zoom
                )
            )
        self.data_train = ConcatDataset(parts)
        self._sampler = MixedBatches(
            len(synthetic),
            len(parts[1]) if len(parts) > 1 else 0,
            self.batch_size_per_device,
            self.real_share,
        )
        self.data_val = ScreenFiles(self.val_dir, classes, self.image_size, scope="buildings")

    def _files_loader(self, dataset: Any, **kwargs: Any) -> DataLoader[Any]:  # noqa: ANN401
        return DataLoader(
            dataset=dataset,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            collate_fn=collate_screens,
            worker_init_fn=lower_priority,
            **kwargs,
        )

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the training dataloader, mixing synthetic and real screens in each batch.

        Returns:
            The training `DataLoader`.
        """
        if self._sampler is None:
            msg = "ScreenFileDataModule.setup() must be called before train_dataloader()."
            raise RuntimeError(msg)
        return self._files_loader(self.data_train, batch_sampler=self._sampler)

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader of labelled real screens.

        Returns:
            The validation `DataLoader`.
        """
        if self.data_val is None:
            msg = "ScreenFileDataModule.setup() must be called before val_dataloader()."
            raise RuntimeError(msg)
        return self._files_loader(self.data_val, batch_size=self.batch_size_per_device)
