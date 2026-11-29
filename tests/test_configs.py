import hydra
from lightning import Trainer, LightningModule, LightningDataModule
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig


def test_train_config(cfg_train: DictConfig) -> None:
    """Instantiate data, model, and trainer from the training config."""
    assert cfg_train
    assert cfg_train.data
    assert cfg_train.model
    assert cfg_train.trainer

    HydraConfig().set_config(cfg_train)

    assert isinstance(hydra.utils.instantiate(cfg_train.data), LightningDataModule)
    assert isinstance(hydra.utils.instantiate(cfg_train.model), LightningModule)
    assert isinstance(hydra.utils.instantiate(cfg_train.trainer), Trainer)


def test_eval_config(cfg_eval: DictConfig) -> None:
    """Instantiate data, model, and trainer from the evaluation config."""
    assert cfg_eval
    assert cfg_eval.data
    assert cfg_eval.model
    assert cfg_eval.trainer

    HydraConfig().set_config(cfg_eval)

    assert isinstance(hydra.utils.instantiate(cfg_eval.data), LightningDataModule)
    assert isinstance(hydra.utils.instantiate(cfg_eval.model), LightningModule)
    assert isinstance(hydra.utils.instantiate(cfg_eval.trainer), Trainer)


def test_predict_config(cfg_predict: DictConfig) -> None:
    """Instantiate data, model, and trainer from the prediction config."""
    assert cfg_predict
    assert cfg_predict.data
    assert cfg_predict.model
    assert cfg_predict.trainer
    assert cfg_predict.output_path

    HydraConfig().set_config(cfg_predict)

    assert isinstance(hydra.utils.instantiate(cfg_predict.data), LightningDataModule)
    assert isinstance(hydra.utils.instantiate(cfg_predict.model), LightningModule)
    assert isinstance(hydra.utils.instantiate(cfg_predict.trainer), Trainer)


def test_export_config(cfg_export: DictConfig) -> None:
    """Instantiate the model and validate export shape and opset settings."""
    assert cfg_export
    assert cfg_export.model
    assert cfg_export.output_path
    assert len(cfg_export.input_shape) == 4
    assert all(int(dim) > 0 for dim in cfg_export.input_shape)
    assert int(cfg_export.opset_version) > 0

    HydraConfig().set_config(cfg_export)

    assert isinstance(hydra.utils.instantiate(cfg_export.model), LightningModule)
