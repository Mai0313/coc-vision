from __future__ import annotations

from typing import TYPE_CHECKING, Any
from pathlib import Path

import hydra
import torch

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
def predict(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run batch inference with a checkpoint on a datamodule prediction set.

    Args:
        cfg: A DictConfig configuration composed by Hydra.

    Returns:
        A tuple of `(metric_dict, object_dict)` with batch count metrics and instantiated objects.

    Raises:
        ValueError: If `cfg.ckpt_path` is not provided.
    """
    if not cfg.ckpt_path:
        msg = "ckpt_path must be provided for prediction."
        raise ValueError(msg)

    log.info(f"Instantiating datamodule <{cfg.data['_target_']}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model['_target_']}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating loggers...")
    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer['_target_']}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

    output_path_cfg = cfg.get("output_path")
    object_dict: dict[str, Any] = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
        "predictions": None,
        "output_path": None,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    log.info("Starting prediction!")
    predictions = trainer.predict(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)
    object_dict["predictions"] = predictions

    if output_path_cfg:
        if predictions is None:
            log.warning("Predictions are None; skipping saving to disk.")
        else:
            output_path = Path(output_path_cfg)
            if trainer.world_size > 1:
                output_path = output_path.with_stem(
                    f"{output_path.stem}_rank{trainer.global_rank}"
                )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(predictions, output_path)
            object_dict["output_path"] = str(output_path)
            log.info(f"Saved predictions to <{output_path}>")

    metric_dict: dict[str, Any] = {
        "num_batches": len(predictions) if predictions is not None else 0
    }

    return metric_dict, object_dict


@hydra.main(config_path=_CONFIG_DIR, config_name="predict.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for batch prediction.

    Args:
        cfg: A DictConfig configuration composed by Hydra.
    """
    extras(cfg)

    predict(cfg)


if __name__ == "__main__":
    main()
