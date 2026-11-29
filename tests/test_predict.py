from pathlib import Path

import torch
import pytest
from lightning import Trainer
from omegaconf import DictConfig, open_dict
from hydra.core.hydra_config import HydraConfig

from lightning_hydra_template.train import train
from lightning_hydra_template.predict import predict
from lightning_hydra_template.models.mnist_module import MNISTLitModule

from tests.helpers.run_command import run_command


def test_train_predict(tmp_path: Path, cfg_train: DictConfig, cfg_predict: DictConfig) -> None:
    """Train one epoch, run prediction on the checkpoint, and verify saved outputs."""
    assert str(tmp_path) == cfg_train.paths.output_dir == cfg_predict.paths.output_dir

    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1

    HydraConfig().set_config(cfg_train)
    train(cfg_train)

    ckpt_path = tmp_path / "checkpoints" / "last.ckpt"
    assert ckpt_path.exists()

    with open_dict(cfg_predict):
        cfg_predict.ckpt_path = str(ckpt_path)

    HydraConfig().set_config(cfg_predict)
    metric_dict, object_dict = predict(cfg_predict)

    output_path = Path(cfg_predict.output_path)
    assert output_path.exists()

    predictions = torch.load(output_path, map_location="cpu", weights_only=True)
    assert isinstance(predictions, list)
    assert len(predictions) > 0
    assert metric_dict["num_batches"] == len(predictions)

    for batch in predictions:
        assert isinstance(batch, dict)
        logits = batch["logits"]
        preds = batch["preds"]
        assert isinstance(logits, torch.Tensor)
        assert isinstance(preds, torch.Tensor)
        assert logits.ndim == 2
        assert logits.shape[0] > 0
        assert logits.shape[1] == 10
        assert preds.shape == (logits.shape[0],)
        assert torch.equal(preds, torch.argmax(logits, dim=1))

    model = object_dict["model"]
    assert isinstance(model, MNISTLitModule)
    model.eval()
    raw_input = torch.randn(4, 1, 28, 28)
    with torch.no_grad():
        raw_output = model.predict_step(raw_input, batch_idx=0)
    assert raw_output["logits"].shape == (4, 10)
    assert raw_output["preds"].shape == (4,)
    assert torch.equal(raw_output["preds"], torch.argmax(raw_output["logits"], dim=1))


@pytest.mark.parametrize("ckpt_path", [None, ""])
def test_predict_requires_ckpt_path(cfg_predict: DictConfig, ckpt_path: str | None) -> None:
    """Raise ValueError when prediction is invoked without a checkpoint path."""
    with open_dict(cfg_predict):
        cfg_predict.ckpt_path = ckpt_path

    HydraConfig().set_config(cfg_predict)
    with pytest.raises(ValueError, match="ckpt_path"):
        predict(cfg_predict)


def test_predict_skips_saving_when_disabled_or_none(
    tmp_path: Path, cfg_train: DictConfig, cfg_predict: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skip writing predictions when output_path is None or trainer returns None."""
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1

    HydraConfig().set_config(cfg_train)
    train(cfg_train)

    ckpt_path = tmp_path / "checkpoints" / "last.ckpt"
    assert ckpt_path.exists()

    default_output = tmp_path / "predictions.pt"
    with open_dict(cfg_predict):
        cfg_predict.ckpt_path = str(ckpt_path)
        cfg_predict.output_path = None

    HydraConfig().set_config(cfg_predict)
    metric_dict, object_dict = predict(cfg_predict)
    assert metric_dict["num_batches"] > 0
    assert object_dict["output_path"] is None
    assert not default_output.exists()

    skipped_output = tmp_path / "skipped_predictions.pt"
    with open_dict(cfg_predict):
        cfg_predict.output_path = str(skipped_output)

    monkeypatch.setattr(Trainer, "predict", lambda *args, **kwargs: None)
    HydraConfig().set_config(cfg_predict)
    none_metric_dict, none_object_dict = predict(cfg_predict)
    assert none_metric_dict["num_batches"] == 0
    assert none_object_dict["predictions"] is None
    assert not skipped_output.exists()


def test_predict_cli_subprocess(
    tmp_path: Path, synthetic_mnist_dir: Path, cfg_train: DictConfig
) -> None:
    """Run the predict CLI in a fresh subprocess against a saved checkpoint."""
    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1

    HydraConfig().set_config(cfg_train)
    train(cfg_train)

    ckpt_path = tmp_path / "checkpoints" / "last.ckpt"
    assert ckpt_path.exists()

    predict_dir = tmp_path / "predict_cli"
    output_path = predict_dir / "predictions.pt"
    run_command([
        "-m",
        "lightning_hydra_template.predict",
        f"ckpt_path={ckpt_path}",
        f"paths.data_dir={synthetic_mnist_dir}",
        "data.train_val_test_split=[128,32,32]",
        f"paths.log_dir={predict_dir}",
        f"hydra.run.dir={predict_dir}",
        f"output_path={output_path}",
        "trainer=cpu",
        "data.num_workers=0",
        "extras.print_config=false",
        "extras.enforce_tags=false",
        "logger=[]",
    ])

    assert output_path.exists()
