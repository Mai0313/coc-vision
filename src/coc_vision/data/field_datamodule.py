"""LightningDataModule for Clash of Clans deployable-field and wall segmentation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from pathlib import Path

from lightning import LightningDataModule
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler

from coc_vision.utils.priority import lower_priority
from coc_vision.data.components.eval_guard import refuse_eval
from coc_vision.data.components.field_datasets import FieldDataset, FieldImageFolder

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.utils.data import Dataset

FieldDatasetLike = FieldDataset | FieldImageFolder | ConcatDataset[Any]


def _resolve_source(source: Path, default_split: str | None = None) -> tuple[Path, Path | None]:
    """Resolve a dataset source path into `(labels_json_path, optional_split_txt_path)`."""
    if source.is_file():
        if source.suffix.lower() == ".json":
            return source, None
        return source.parent / "labels.json", source
    labels_path = source / "labels.json"
    if default_split is not None and (source / default_split).is_file():
        return labels_path, source / default_split
    return labels_path, None


def _collect_image_paths(dataset: Dataset[Any]) -> list[Path]:
    """Collect all `image_paths` recursively from `FieldDataset`, `FieldImageFolder`, or `ConcatDataset`."""
    if isinstance(dataset, FieldDataset | FieldImageFolder):
        return list(dataset.image_paths)
    if isinstance(dataset, ConcatDataset):
        paths: list[Path] = []
        for sub in dataset.datasets:
            paths.extend(_collect_image_paths(sub))
        return paths
    return []


class FieldDataModule(LightningDataModule):
    """DataModule for field segmentation mixing synthetic and pseudo-labelled real frames.

    Args:
        coc_data_dir: Root CoC data directory for resolving relative image paths.
        synth_train_dirs: Synthetic dataset directories or split files for training.
        real_train_dirs: Pseudo-labelled real dataset directories or split files for training.
        val_sources: Validation sources (directories, `labels.json`, or `*.txt` split files).
        test_sources: Test sources (directories, `labels.json`, or `*.txt` split files).
        predict_sources: Prediction sources; falls back to `test_sources` when empty.
        real_share: Sampling weight fraction for real frames when both synthetic and real sets are non-empty.
        eval_dir: Protected test directory; raises if any training or validation source or image filename overlaps it.
        image_size: Network input `(height, width)`.
        out_stride: Output mask stride relative to `image_size`.
        batch_size: Total batch size across devices.
        num_workers: Number of DataLoader workers for training.
        pin_memory: Whether to pin CPU memory in DataLoaders.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        coc_data_dir: str,
        synth_train_dirs: Sequence[str] = (),
        real_train_dirs: Sequence[str] = (),
        val_sources: Sequence[str] = (),
        test_sources: Sequence[str] = (),
        predict_sources: Sequence[str] = (),
        real_share: float = 0.35,
        eval_dir: str | None = None,
        image_size: Sequence[int] = (576, 1024),
        out_stride: int = 4,
        batch_size: int = 8,
        num_workers: int = 2,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        # Convert OmegaConf containers to plain Python types before save_hyperparameters so checkpoints load with weights_only=True.
        coc_data_dir = str(coc_data_dir)
        synth_train_dirs = [str(d) for d in synth_train_dirs]
        real_train_dirs = [str(d) for d in real_train_dirs]
        val_sources = [str(s) for s in val_sources]
        test_sources = [str(s) for s in test_sources]
        predict_sources = [str(s) for s in predict_sources]
        eval_dir = str(eval_dir) if eval_dir is not None else None
        image_size = (int(image_size[0]), int(image_size[1]))

        self.save_hyperparameters(logger=False)

        self.coc_data_dir = Path(coc_data_dir)
        self.synth_train_dirs = [Path(d) for d in synth_train_dirs]
        self.real_train_dirs = [Path(d) for d in real_train_dirs]
        self.val_sources = [Path(s) for s in val_sources]
        self.test_sources = [Path(s) for s in test_sources]
        self.predict_sources = [Path(s) for s in predict_sources]
        self.real_share = float(real_share)
        self.eval_dir = Path(eval_dir) if eval_dir is not None else None
        self.image_size = image_size
        self.out_stride = int(out_stride)
        self.batch_size = int(batch_size)
        self.batch_size_per_device = self.batch_size
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)

        refuse_eval(
            self.eval_dir, [*self.synth_train_dirs, *self.real_train_dirs, *self.val_sources]
        )

        self.data_train: FieldDatasetLike | None = None
        self.data_val: Dataset[Any] | None = None
        self.data_test: Dataset[Any] | None = None
        self.data_predict: Dataset[Any] | None = None
        self._train_sampler: WeightedRandomSampler | None = None

    def _build_sources(
        self,
        sources: Sequence[Path],
        default_split: str | None = None,
        eval_dir: Path | None = None,
    ) -> list[FieldDataset | FieldImageFolder]:
        datasets: list[FieldDataset | FieldImageFolder] = []
        for src in sources:
            labels_path, split_path = _resolve_source(src, default_split=default_split)
            if labels_path.is_file():
                datasets.append(
                    FieldDataset(
                        labels_path=labels_path,
                        coc_data_dir=self.coc_data_dir,
                        image_size=self.image_size,
                        out_stride=self.out_stride,
                        split_file=split_path,
                        eval_dir=eval_dir,
                    )
                )
            elif src.is_dir():
                datasets.append(
                    FieldImageFolder(
                        folder=src, image_size=self.image_size, out_stride=self.out_stride
                    )
                )
            else:
                msg = f"Field dataset source not found: {src}"
                raise FileNotFoundError(msg)
        return datasets

    def _check_eval_basename_collisions(self, train_paths: Sequence[Path]) -> None:
        if self.eval_dir is None or not self.eval_dir.exists():
            return
        eval_names = {p.name for p in self.eval_dir.rglob("*") if p.is_file()}
        collisions = sorted({str(p) for p in train_paths if p.name in eval_names})
        if collisions:
            msg = (
                f"Training images share filenames with eval_dir {self.eval_dir}: {collisions[:5]}"
            )
            raise ValueError(msg)

    def _setup_train(self) -> None:
        synth_list = self._build_sources(
            self.synth_train_dirs, default_split="train.txt", eval_dir=self.eval_dir
        )
        real_list = self._build_sources(
            self.real_train_dirs, default_split="train.txt", eval_dir=self.eval_dir
        )
        all_parts = [*synth_list, *real_list]
        if not all_parts:
            msg = "FieldDataModule requires at least one training source."
            raise RuntimeError(msg)
        self.data_train = ConcatDataset(all_parts) if len(all_parts) > 1 else all_parts[0]
        train_paths = _collect_image_paths(self.data_train)
        refuse_eval(self.eval_dir, train_paths)
        self._check_eval_basename_collisions(train_paths)

        n_synth = sum(len(ds) for ds in synth_list)
        n_real = sum(len(ds) for ds in real_list)
        if n_synth > 0 and n_real > 0 and 0.0 < self.real_share < 1.0:
            w_synth = (1.0 - self.real_share) / n_synth
            w_real = self.real_share / n_real
            weights = [w_synth] * n_synth + [w_real] * n_real
            self._train_sampler = WeightedRandomSampler(
                weights=weights, num_samples=n_synth + n_real, replacement=True
            )
        else:
            self._train_sampler = None

    def setup(self, stage: str | None = None) -> None:
        """Prepare datasets for `fit`, `validate`, `test`, or `predict`.

        Args:
            stage: Lightning stage name, or `None` for all stages.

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

        if stage in ("fit", None) and self.data_train is None:
            self._setup_train()

        if stage in ("fit", "validate", None) and self.data_val is None and self.val_sources:
            val_list = self._build_sources(
                self.val_sources, default_split="val.txt", eval_dir=self.eval_dir
            )
            self.data_val = ConcatDataset(val_list) if len(val_list) > 1 else val_list[0]
            val_paths = _collect_image_paths(self.data_val)
            refuse_eval(self.eval_dir, val_paths)
            self._check_eval_basename_collisions(val_paths)

        if stage in ("test", None) and self.data_test is None and self.test_sources:
            test_list = self._build_sources(self.test_sources)
            self.data_test = ConcatDataset(test_list) if len(test_list) > 1 else test_list[0]

        if stage == "predict" and self.data_predict is None:
            sources = self.predict_sources or self.test_sources
            if sources:
                pred_list = self._build_sources(sources)
                self.data_predict = (
                    ConcatDataset(pred_list) if len(pred_list) > 1 else pred_list[0]
                )

    def train_dataloader(self) -> DataLoader[Any]:
        """Return the training DataLoader."""
        if self.data_train is None:
            msg = "FieldDataModule.setup('fit') must be called before train_dataloader()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            shuffle=self._train_sampler is None,
            sampler=self._train_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            worker_init_fn=lower_priority,
            drop_last=len(self.data_train) >= self.batch_size_per_device,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Return the validation DataLoader with `num_workers=0`."""
        if self.data_val is None:
            msg = "FieldDataModule.setup('validate') must be called before val_dataloader()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            shuffle=False,
            num_workers=0,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Return the test DataLoader with `num_workers=0`."""
        if self.data_test is None:
            msg = "FieldDataModule.setup('test') must be called before test_dataloader()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            shuffle=False,
            num_workers=0,
            pin_memory=self.pin_memory,
        )

    def predict_dataloader(self) -> DataLoader[Any]:
        """Return the prediction DataLoader with `num_workers=0`."""
        if self.data_predict is None:
            msg = "FieldDataModule.setup('predict') must be called before predict_dataloader()."
            raise RuntimeError(msg)
        return DataLoader(
            dataset=self.data_predict,
            batch_size=self.batch_size_per_device,
            shuffle=False,
            num_workers=0,
            pin_memory=self.pin_memory,
        )
