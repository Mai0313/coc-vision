import os
from typing import Any
import logging
from pathlib import Path
import warnings

import torch
import pytest
from lightning import Trainer
from omegaconf import OmegaConf, DictConfig
from hydra.conf import JobConf, HydraConf
from hydra.types import RunMode
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.callbacks import ModelSummary
from lightning_utilities.core.rank_zero import rank_zero_only

from lightning_hydra_template.utils import (
    RankedLogger,
    extras,
    enforce_tags,
    task_wrapper,
    get_metric_value,
    print_config_tree,
    setup_project_root,
    instantiate_loggers,
    log_hyperparameters,
    instantiate_callbacks,
)
from lightning_hydra_template.models.components.simple_dense_net import SimpleDenseNet


def test_ranked_logger_formatting_and_rank_filtering(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Support %-formatting args and keyword-only rank filtering."""
    logger = RankedLogger("test.ranked.logger", rank_zero_only=False)
    monkeypatch.setattr(rank_zero_only, "rank", 0, raising=False)
    with caplog.at_level(logging.INFO, logger="test.ranked.logger"):
        logger.info("val=%s", 42)
        logger.info("rank0_only", rank=0)
        logger.info("rank1_only", rank=1)

    assert "val=42" in caplog.text
    assert "rank0_only" in caplog.text
    assert "rank1_only" not in caplog.text


def test_get_metric_value() -> None:
    """Extract float values from tensors and scalars, handle None, and reject missing keys."""
    metrics: dict[str, Any] = {"tensor_metric": torch.tensor(0.75), "float_metric": 0.5}

    assert get_metric_value(metrics, "tensor_metric") == pytest.approx(0.75)
    assert get_metric_value(metrics, "float_metric") == pytest.approx(0.5)
    assert get_metric_value(metrics, None) is None

    with pytest.raises(KeyError, match="missing"):
        get_metric_value(metrics, "missing")


def test_instantiate_callbacks() -> None:
    """Handle empty configs, skip non-target entries, and instantiate valid callbacks."""
    assert instantiate_callbacks(None) == []
    assert instantiate_callbacks(OmegaConf.create({})) == []

    cfg = OmegaConf.create({
        "ignored": {"some_key": 1},
        "summary": {"_target_": "lightning.pytorch.callbacks.ModelSummary", "max_depth": 1},
    })
    assert isinstance(cfg, DictConfig)
    callbacks = instantiate_callbacks(cfg)
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], ModelSummary)


def test_instantiate_loggers(tmp_path: Path) -> None:
    """Handle empty configs, skip non-target entries, and instantiate valid loggers."""
    assert instantiate_loggers(None) == []
    assert instantiate_loggers(OmegaConf.create({})) == []

    cfg = OmegaConf.create({
        "ignored": {"some_key": 1},
        "csv": {"_target_": "lightning.pytorch.loggers.CSVLogger", "save_dir": str(tmp_path)},
    })
    assert isinstance(cfg, DictConfig)
    loggers = instantiate_loggers(cfg)
    assert len(loggers) == 1
    assert isinstance(loggers[0], CSVLogger)


def test_print_config_tree_saves_file(tmp_path: Path) -> None:
    """Write config_tree.log to paths.output_dir when save_to_file is enabled."""
    cfg = OmegaConf.create({"paths": {"output_dir": str(tmp_path)}, "seed": 42})
    assert isinstance(cfg, DictConfig)

    print_config_tree(cfg, print_order=("paths", "missing_field"), resolve=True, save_to_file=True)

    output_file = tmp_path / "config_tree.log"
    assert output_file.exists()
    content = output_file.read_text(encoding="utf-8")
    assert "seed" in content


def test_extras_handles_missing_and_enabled_options(tmp_path: Path) -> None:
    """Handle missing extras cleanly and apply ignore_warnings and print_config."""
    empty_cfg = OmegaConf.create({"extras": None})
    assert isinstance(empty_cfg, DictConfig)
    extras(empty_cfg)

    cfg = OmegaConf.create({
        "paths": {"output_dir": str(tmp_path)},
        "extras": {"ignore_warnings": True, "enforce_tags": False, "print_config": True},
    })
    assert isinstance(cfg, DictConfig)
    with warnings.catch_warnings():
        extras(cfg)

    assert (tmp_path / "config_tree.log").exists()


def test_enforce_tags_multirun_empty_raises(tmp_path: Path) -> None:
    """Reject empty tags during a Hydra multirun and save provided tags to file."""
    hydra_cfg = OmegaConf.structured(HydraConf(mode=RunMode.MULTIRUN, job=JobConf(id="0")))
    multirun_cfg = OmegaConf.create({
        "hydra": hydra_cfg,
        "paths": {"output_dir": str(tmp_path)},
        "tags": [],
    })
    assert isinstance(multirun_cfg, DictConfig)
    HydraConfig().set_config(multirun_cfg)
    try:
        with pytest.raises(ValueError, match="tags"):
            enforce_tags(multirun_cfg)
    finally:
        GlobalHydra.instance().clear()

    tagged_cfg = OmegaConf.create({"paths": {"output_dir": str(tmp_path)}, "tags": ["smoke"]})
    assert isinstance(tagged_cfg, DictConfig)
    enforce_tags(tagged_cfg, save_to_file=True)
    assert (tmp_path / "tags.log").exists()


def test_task_wrapper_returns_and_propagates_exception(tmp_path: Path) -> None:
    """Return wrapped task results on success and re-raise task exceptions."""
    cfg = OmegaConf.create({"paths": {"output_dir": str(tmp_path)}})
    assert isinstance(cfg, DictConfig)

    @task_wrapper
    def _ok(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
        return {"acc": 1.0}, {"cfg": cfg}

    metrics, objs = _ok(cfg)
    assert metrics == {"acc": 1.0}
    assert objs["cfg"] is cfg

    @task_wrapper
    def _fail(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
        msg = "boom"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="boom"):
        _fail(cfg)


def test_log_hyperparameters(tmp_path: Path) -> None:
    """Log parameter counts to trainer loggers and skip when no logger is attached."""
    cfg = OmegaConf.create({
        "model": {"name": "mnist"},
        "data": {"batch_size": 32},
        "trainer": {"max_epochs": 1},
    })
    model = SimpleDenseNet()

    trainer_no_logger = Trainer(accelerator="cpu", devices=1, logger=False)
    log_hyperparameters({"cfg": cfg, "model": model, "trainer": trainer_no_logger})

    csv_logger = CSVLogger(save_dir=str(tmp_path))
    trainer_with_logger = Trainer(accelerator="cpu", devices=1, logger=csv_logger)
    log_hyperparameters({"cfg": cfg, "model": model, "trainer": trainer_with_logger})
    csv_logger.save()
    hparams_file = Path(csv_logger.log_dir) / "hparams.yaml"
    assert hparams_file.exists()
    logged_hparams = OmegaConf.load(hparams_file)
    assert isinstance(logged_hparams, DictConfig)
    assert logged_hparams["model/params/total"] > 0


def test_setup_project_root_falls_back_to_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fall back to cwd when no .project-root ancestor or PROJECT_ROOT env var exists."""
    monkeypatch.delenv("PROJECT_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)

    root = setup_project_root(tmp_path / "site-packages" / "pkg" / "train.py")

    assert root == tmp_path
    assert os.environ.get("PROJECT_ROOT") == str(tmp_path)
