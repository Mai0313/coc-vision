from __future__ import annotations

from typing import TYPE_CHECKING, Any

import hydra

from lightning_hydra_template.utils import (
    RankedLogger,
    extras,
    task_wrapper,
    setup_project_root,
    instantiate_loggers,
    log_hyperparameters,
)

if TYPE_CHECKING:
    from lightning import Trainer, LightningModule, LightningDataModule
    from omegaconf import DictConfig
    from lightning.pytorch.loggers import Logger

_PROJECT_ROOT = setup_project_root(__file__)
_CONFIG_DIR = str(_PROJECT_ROOT / "configs")

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def evaluate(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate a checkpoint on a datamodule test set.

    Args:
        cfg: A DictConfig configuration composed by Hydra.

    Returns:
        A tuple of `(metric_dict, object_dict)` with logged metrics and instantiated objects.

    Raises:
        ValueError: If `cfg.ckpt_path` is not provided.
    """
    if not cfg.ckpt_path:
        msg = "ckpt_path must be provided for evaluation."
        raise ValueError(msg)

    log.info(f"Instantiating datamodule <{cfg.data['_target_']}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model['_target_']}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating loggers...")
    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer['_target_']}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    log.info("Starting testing!")
    trainer.test(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)

    metric_dict = trainer.callback_metrics

    return metric_dict, object_dict


@hydra.main(config_path=_CONFIG_DIR, config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for evaluation.

    Args:
        cfg: A DictConfig configuration composed by Hydra.
    """
    extras(cfg)

    evaluate(cfg)


if __name__ == "__main__":
    main()
