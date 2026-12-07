from __future__ import annotations

import json
from pathlib import Path

import hydra
from hydra import compose, initialize_config_dir
import numpy as np
import torch
import pytest
from omegaconf import open_dict
from hydra.core.hydra_config import HydraConfig

from coc_vision.train import train
from coc_vision.export import export
from coc_vision.predict import predict
from coc_vision.models.components.field_geometry import FIELD_CHANNELS

from tests.test_field_data import _write_field_split

_CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def test_field_train_export_onnx_and_predict(tmp_path: Path) -> None:
    """Train FieldLitModule 1 epoch, export ONNX with weights_only=True, verify ORT parity, and run predict."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    synth_dir = _write_field_split(tmp_path / "synth", count=4, with_lattice=True)
    val_dir = _write_field_split(tmp_path / "val", count=2, with_lattice=True)
    test_dir = _write_field_split(tmp_path / "eval" / "field", count=2, with_lattice=True)

    train_out = tmp_path / "train_out"
    export_out = tmp_path / "export_out"
    predict_out = tmp_path / "predict_out"

    with initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg_train = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=[
                "experiment=field_v1",
                "trainer=cpu",
                "trainer.max_epochs=1",
                "trainer.precision=32-true",
                "logger=[]",
                "extras.print_config=false",
                "extras.enforce_tags=false",
                f"paths.output_dir={train_out}",
                f"paths.log_dir={train_out}",
                f"paths.coc_data_dir={tmp_path}",
                f"data.synth_train_dirs=[{synth_dir}]",
                "data.real_train_dirs=[]",
                f"data.val_sources=[{val_dir}]",
                f"data.test_sources=[{test_dir}]",
                "data.image_size=[64,128]",
                "data.batch_size=2",
                "data.num_workers=0",
                "data.pin_memory=false",
                "model.net.backbone=resnet18",
                "model.net.pretrained=false",
                "model.net.fpn_channels=32",
                "model.net.head_channels=16",
                "model.warmup_epochs=0",
            ],
        )

    with open_dict(cfg_train):
        cfg_train.callbacks.early_stopping = None
    HydraConfig().set_config(cfg_train)
    train(cfg_train)

    ckpt_path = train_out / "checkpoints" / "last.ckpt"
    assert ckpt_path.exists()

    with initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg_export = compose(
            config_name="export.yaml",
            return_hydra_config=True,
            overrides=[
                "experiment=field_v1",
                f"ckpt_path={ckpt_path}",
                f"paths.output_dir={export_out}",
                f"paths.log_dir={export_out}",
                f"paths.coc_data_dir={tmp_path}",
                f"data.test_sources=[{test_dir}]",
                "data.image_size=[64,128]",
                "data.batch_size=2",
                "data.num_workers=0",
                "data.pin_memory=false",
                "model.net.backbone=resnet18",
                "model.net.pretrained=false",
                "model.net.fpn_channels=32",
                "model.net.head_channels=16",
                "extras.print_config=false",
                "extras.enforce_tags=false",
            ],
        )
    HydraConfig().set_config(cfg_export)
    metric_dict, object_dict = export(cfg_export)

    onnx_path = Path(object_dict["output_path"])
    assert onnx_path.exists()
    onnx.checker.check_model(str(onnx_path))
    assert float(metric_dict["max_abs_diff"]) < 1e-4

    labels_path = Path(object_dict["labels_path"])
    assert labels_path.exists()
    labels_meta = json.loads(labels_path.read_text(encoding="utf-8"))
    assert labels_meta["task"] == "field"
    assert labels_meta["channels"] == list(FIELD_CHANNELS)
    assert labels_meta["image_size"] == [64, 128]
    assert labels_meta["out_stride"] == 4

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    batch_in = torch.rand(2, 3, 64, 128)
    with torch.no_grad():
        expected = object_dict["export_module"](batch_in)
    ort_out = torch.from_numpy(np.asarray(session.run(None, {input_name: batch_in.numpy()})[0]))
    assert ort_out.shape == (2, 3, 16, 32)
    assert torch.allclose(ort_out, expected, atol=1e-4)

    with initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg_predict = compose(
            config_name="predict.yaml",
            return_hydra_config=True,
            overrides=[
                "experiment=field_v1",
                "trainer=cpu",
                "trainer.precision=32-true",
                f"ckpt_path={ckpt_path}",
                f"paths.output_dir={predict_out}",
                f"paths.log_dir={predict_out}",
                f"paths.coc_data_dir={tmp_path}",
                f"data.test_sources=[{test_dir}]",
                "data.image_size=[64,128]",
                "data.batch_size=2",
                "data.num_workers=0",
                "data.pin_memory=false",
                "model.net.backbone=resnet18",
                "model.net.pretrained=false",
                "model.net.fpn_channels=32",
                "model.net.head_channels=16",
                "logger=[]",
                "extras.print_config=false",
                "extras.enforce_tags=false",
            ],
        )
    HydraConfig().set_config(cfg_predict)
    pred_metrics, pred_objs = predict(cfg_predict)
    assert pred_metrics["num_batches"] == 1
    assert Path(pred_objs["output_path"]).exists()


def test_field_v2_lite_mobilenetv4_stride2_onnx_export(tmp_path: Path) -> None:
    """Verify `field_v2_lite` (`mobilenetv4_conv_small`, `out_stride=2`) exports to ONNX with ORT parity."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    export_out = tmp_path / "export_v2_lite"
    with initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg_export = compose(
            config_name="export.yaml",
            return_hydra_config=True,
            overrides=[
                "experiment=field_v2_lite",
                "ckpt_path=placeholder.ckpt",
                f"paths.output_dir={export_out}",
                f"paths.log_dir={export_out}",
                f"paths.coc_data_dir={tmp_path}",
                "data.image_size=[64,128]",
                "model.net.pretrained=false",
                "verify=false",
                "extras.print_config=false",
                "extras.enforce_tags=false",
            ],
        )
    HydraConfig().set_config(cfg_export)
    lit = hydra.utils.instantiate(cfg_export.model)
    ckpt_path = tmp_path / "v2_lite.ckpt"
    torch.save({"state_dict": lit.state_dict()}, ckpt_path)

    with open_dict(cfg_export):
        cfg_export.ckpt_path = str(ckpt_path)
    metric_dict, object_dict = export(cfg_export)
    _ = metric_dict

    onnx_path = Path(object_dict["output_path"])
    onnx.checker.check_model(str(onnx_path))
    labels_meta = json.loads(Path(object_dict["labels_path"]).read_text(encoding="utf-8"))
    assert labels_meta["out_stride"] == 2

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    batch_in = torch.rand(2, 3, 64, 128)
    with torch.no_grad():
        expected = object_dict["export_module"](batch_in)
    ort_out = torch.from_numpy(np.asarray(session.run(None, {input_name: batch_in.numpy()})[0]))
    assert ort_out.shape == (2, 3, 32, 64)
    assert torch.allclose(ort_out, expected, atol=1e-4)
