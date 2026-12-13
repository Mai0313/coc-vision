from __future__ import annotations

from typing import TYPE_CHECKING, Any
from pathlib import Path

from torch.utils.data import DataLoader, ConcatDataset

from coc_vision.data.unit_icon_datamodule import UnitIconDataModule
from coc_vision.utils.priority import lower_priority
from coc_vision.data.components.eval_guard import refuse_eval
from coc_vision.data.components.screen_files import ScreenFiles, MixedBatches
from coc_vision.data.components.unit_icon_datasets import ScreenFolder, collate_screens

if TYPE_CHECKING:
    from collections.abc import Sequence


class ScreenFileDataModule(UnitIconDataModule):
    """Training and validation that only read labelled screens from files, never drawing one.

    Training reads the synthetic sets `synthesize` writes and, given `train_lists`, real screens labelled by `pseudo_label`, `real_share` of every batch from them; boxes with no class (the real screens' uncertain detections and card row) teach nothing either way. Each training screen is degraded and colour-jittered as it loads, and a real one also zoomed into by up to `real_zoom`. Validation reads `val_lists`, labelled real screens scored on buildings only. Test and prediction stages read the real exam and screen folders without requiring training files on disk. `configs/data/dataset/<name>.yaml` names the synthetic sets and the lists of one dataset version.

    The classes and label map come from the icons and buildings, as for `UnitIconDataModule`.

    Args:
        icons_dir: Directory with the icons' `manifest.json`.
        buildings_dir: The buildings folder's version directory.
        data_root: The folder every real screen's `file` is relative to.
        synthetic_dirs: Synthetic set folders (`labels.json`, `frames/`).
        val_lists: Lists of labelled real screens for choosing the checkpoint.
        train_lists: Lists of labelled real screens to train on, or empty for synthetic screens only.
        real_share: Share of each training batch from `train_lists`.
        real_zoom: Largest zoom of the random crop of a real training screen.
        eval_dir: The test set's folder, which no screen or source may lie in.
        battle_dir: Labelled battle screens for testing, or `None`.
        exams_dir: Labelled menu screens for testing, or `None`.
        building_exams_dir: Labelled village screens for testing buildings, or `None`.
        predict_dir: Unlabelled screens `predict` runs on, or `None` to reuse the test set.
        default_world: Village (`day` or `night`) assumed for screens not listed in `worlds.tsv`.
        image_size: Network input `(height, width)`.
        batch_size: Screens per batch; training runs on one device.
        num_workers: Loader worker processes, each below normal priority.
        pin_memory: Whether to pin memory in data loaders.
        gpu_augment: Whether training runs image degradation and color jitter in batched GPU ops instead of CPU dataloader workers.
        night_buildings: Append builder base building classes after all existing classes.
        bubbles_dir: Optional directory of extracted overhead bubble indicators (`manifest.json`), or `None`.

    Raises:
        ValueError: If a screen or a source lies inside `eval_dir`.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        icons_dir: str,
        buildings_dir: str,
        data_root: str,
        synthetic_dirs: Sequence[str],
        val_lists: Sequence[str],
        train_lists: Sequence[str] = (),
        real_share: float = 0.3,
        real_zoom: float = 1.25,
        eval_dir: str | None = None,
        battle_dir: str | None = None,
        exams_dir: str | None = None,
        building_exams_dir: str | None = None,
        predict_dir: str | None = None,
        default_world: str = "day",
        image_size: Sequence[int] = (576, 1024),
        batch_size: int = 32,
        num_workers: int = 2,
        pin_memory: bool = False,
        gpu_augment: bool = True,
        bubbles_dir: str | None = None,
        night_buildings: bool = False,
    ) -> None:
        # Plain types before the hyperparameters are saved: a checkpoint holding OmegaConf containers does not load with `weights_only=True`.
        synthetic_dirs = [str(d) for d in synthetic_dirs]
        val_lists = [str(f) for f in val_lists]
        train_lists = [str(f) for f in train_lists]
        image_size = (int(image_size[0]), int(image_size[1]))
        super().__init__(
            icons_dir,
            battle_dir=battle_dir,
            exams_dir=exams_dir,
            predict_dir=predict_dir,
            default_world=default_world,
            building_exams_dir=building_exams_dir,
            image_size=image_size,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            buildings_dir=buildings_dir,
            eval_dir=eval_dir,
            bubbles_dir=bubbles_dir,
            night_buildings=night_buildings,
        )
        self.data_root = Path(data_root)
        self.synthetic_dirs = [Path(d) for d in synthetic_dirs]
        self.val_lists = [Path(f) for f in val_lists]
        self.train_lists = [Path(f) for f in train_lists]
        self.real_share = real_share
        self.real_zoom = real_zoom
        self.gpu_augment = bool(gpu_augment)
        refuse_eval(eval_dir, [*self.synthetic_dirs, *self.val_lists, *self.train_lists])
        self._sampler: MixedBatches | None = None

    def _listed(self, lists: Sequence[Path], **kwargs: Any) -> ConcatDataset[Any]:  # noqa: ANN401
        """Read each list's screens, labelled by the `labels.json` beside it."""
        classes = self.labels["classes"]
        return ConcatDataset([
            ScreenFiles(
                f.parent / "labels.json",
                self.data_root,
                classes,
                self.image_size,
                only=f,
                eval_dir=self.eval_dir,
                **kwargs,
            )
            for f in lists
        ])

    def setup(self, stage: str | None = None) -> None:
        """Read the training and validation files, and set up real exam or predict screens per stage.

        Args:
            stage: Lightning stage (`"fit"`, `"validate"`, `"test"`, or `"predict"`).

        Raises:
            RuntimeError: If training runs on more than one device, `batch_size` is not divisible by `trainer.world_size`, or no test/validation data exists on disk for test evaluation.
        """
        if self.trainer is not None:
            if self.batch_size % self.trainer.world_size != 0:
                msg = (
                    f"Batch size ({self.batch_size}) is not divisible by "
                    f"the number of devices ({self.trainer.world_size})."
                )
                raise RuntimeError(msg)
            self.batch_size_per_device = self.batch_size // self.trainer.world_size
        if stage in ("fit", "validate", None) and self.data_train is None:
            if self.trainer is not None and self.trainer.world_size > 1:
                msg = "ScreenFileDataModule trains on one device only."
                raise RuntimeError(msg)
            classes = self.labels["classes"]
            synthetic = ConcatDataset([
                ScreenFiles(
                    d / "labels.json",
                    d / "frames",
                    classes,
                    self.image_size,
                    augment=True,
                    eval_dir=self.eval_dir,
                    gpu_augment=self.gpu_augment,
                )
                for d in self.synthetic_dirs
            ])
            parts: list[Any] = [synthetic]
            if self.train_lists:
                parts.append(
                    self._listed(
                        self.train_lists,
                        augment=True,
                        zoom=self.real_zoom,
                        gpu_augment=self.gpu_augment,
                    )
                )
            self.data_train = ConcatDataset(parts)
            self._sampler = MixedBatches(
                len(synthetic),
                len(parts[1]) if len(parts) > 1 else 0,
                self.batch_size_per_device,
                self.real_share,
            )
            self.data_val = self._listed(self.val_lists, scope="buildings")
        need_test = stage in ("test", None) or (stage == "predict" and self.predict_dir is None)
        if need_test and self.data_test is None:
            exams = self._exam_datasets()
            if exams:
                self.data_test = ConcatDataset(exams)
            elif self.data_val is not None:
                self.data_test = self.data_val
            elif self.val_lists and all(f.is_file() for f in self.val_lists):
                self.data_val = self._listed(self.val_lists, scope="buildings")
                self.data_test = self.data_val
            else:
                msg = "No exam datasets or validation split files were found on disk."
                raise RuntimeError(msg)
        if stage == "predict" and self.data_predict is None:
            self.data_predict = (
                ScreenFolder(self.predict_dir, self.image_size, self.default_world)
                if self.predict_dir is not None
                else self.data_test
            )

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

    def set_augment(self, enabled: bool) -> None:
        """Toggle load-time degradations and cropping on training screen files."""
        datasets = getattr(self.data_train, "datasets", (self.data_train,))
        for ds in datasets:
            sub = getattr(ds, "datasets", (ds,))
            for item in sub:
                if isinstance(item, ScreenFiles):
                    item.set_augment(enabled)

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader of labelled real screens.

        Returns:
            The validation `DataLoader`.
        """
        if self.data_val is None:
            msg = "ScreenFileDataModule.setup() must be called before val_dataloader()."
            raise RuntimeError(msg)
        # Small validation splits do not benefit from persistent forked/spawned worker pools.
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=0,
            pin_memory=self.pin_memory,
            collate_fn=collate_screens,
        )
