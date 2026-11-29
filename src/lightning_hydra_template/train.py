from __future__ import annotations

from typing import TYPE_CHECKING, Any

import hydra
import lightning
from lightning.pytorch.callbacks import ModelCheckpoint

from lightning_hydra_template.utils import (
    RankedLogger,
    extras,
    task_wrapper,
    get_metric_value,
    setup_project_root,
    instantiate_loggers,
    log_hyperparameters,
    instantiate_callbacks,
)

if TYPE_CHECKING:
    from lightning import Trainer, Callback, LightningModule, LightningDataModule
    from omegaconf import DictConfig
    from lightning.pytorch.loggers import Logger

_PROJECT_ROOT = setup_project_root(__file__)
_CONFIG_DIR = str(_PROJECT_ROOT / "configs")

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def train(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train the model and optionally evaluate on the test set.

    Args:
        cfg: A DictConfig configuration composed by Hydra.

    Returns:
        A tuple of `(metric_dict, object_dict)` with logged metrics and instantiated objects.
    """
    if cfg.get("seed") is not None:
        lightning.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data['_target_']}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model['_target_']}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating callbacks...")
    callbacks: list[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer['_target_']}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_cb = trainer.checkpoint_callback
        ckpt_path: str | None = (
            ckpt_cb.best_model_path if isinstance(ckpt_cb, ModelCheckpoint) else ""
        )
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics

    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(config_path=_CONFIG_DIR, config_name="train.yaml")
def main(cfg: DictConfig) -> float | None:
    """Main entry point for training.

    Args:
        cfg: A DictConfig configuration composed by Hydra.

    Returns:
        Optional optimized metric value for hyperparameter search.
    """
    extras(cfg)

    metric_dict, _ = train(cfg)

    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    return metric_value


if __name__ == "__main__":
    main()
