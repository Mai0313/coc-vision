from pathlib import Path

import pytest
from omegaconf import DictConfig, open_dict
from hydra.core.hydra_config import HydraConfig

from lightning_hydra_template.eval import evaluate
from lightning_hydra_template.train import train

from tests.helpers.run_command import run_command


def test_train_eval(tmp_path: Path, cfg_train: DictConfig, cfg_eval: DictConfig) -> None:
    """Train one epoch, then evaluate the saved checkpoint and compare test accuracy."""
    assert str(tmp_path) == cfg_train.paths.output_dir == cfg_eval.paths.output_dir

    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1
        cfg_train.test = True

    HydraConfig().set_config(cfg_train)
    train_metric_dict, _ = train(cfg_train)

    ckpt_path = tmp_path / "checkpoints" / "last.ckpt"
    assert ckpt_path.exists()

    with open_dict(cfg_eval):
        cfg_eval.ckpt_path = str(ckpt_path)

    HydraConfig().set_config(cfg_eval)
    test_metric_dict, _ = evaluate(cfg_eval)

    train_acc = float(train_metric_dict["test/acc"])
    eval_acc = float(test_metric_dict["test/acc"])
    assert eval_acc > 0.0
    assert abs(train_acc - eval_acc) < 1e-3


def test_eval_requires_ckpt_path(cfg_eval: DictConfig) -> None:
    """Raise ValueError when evaluation is invoked without a checkpoint path."""
    with open_dict(cfg_eval):
        cfg_eval.ckpt_path = None

    HydraConfig().set_config(cfg_eval)
    with pytest.raises(ValueError, match="ckpt_path"):
        evaluate(cfg_eval)


def test_eval_cli_subprocess(
    tmp_path: Path, synthetic_mnist_dir: Path, cfg_train: DictConfig
) -> None:
    """Run the evaluate CLI in a fresh subprocess against a saved checkpoint."""
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1

    HydraConfig().set_config(cfg_train)
    train(cfg_train)

    ckpt_path = tmp_path / "checkpoints" / "last.ckpt"
    assert ckpt_path.exists()

    eval_dir = tmp_path / "eval_cli"
    run_command([
        "-m",
        "lightning_hydra_template.eval",
        f"ckpt_path={ckpt_path}",
        f"paths.data_dir={synthetic_mnist_dir}",
        "data.train_val_test_split=[128,32,32]",
        f"paths.log_dir={eval_dir}",
        f"hydra.run.dir={eval_dir}",
        "trainer=cpu",
        "data.num_workers=0",
        "extras.print_config=false",
        "extras.enforce_tags=false",
        "logger=[]",
    ])
