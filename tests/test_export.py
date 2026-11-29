from pathlib import Path

import numpy as np
import torch
from torch import nn
import pytest
from omegaconf import DictConfig, open_dict
from hydra.core.hydra_config import HydraConfig

from lightning_hydra_template.train import train
from lightning_hydra_template.export import export, _verify_onnx_model

from tests.helpers.run_command import run_command


class _NaNOutputModule(nn.Module):
    """Minimal module returning NaN outputs to test non-finite ONNX verification."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * float("nan")


def test_train_export_onnx(tmp_path: Path, cfg_train: DictConfig, cfg_export: DictConfig) -> None:
    """Train one epoch, export to ONNX, and verify dynamic batch parity in ONNX Runtime."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    assert str(tmp_path) == cfg_train.paths.output_dir == cfg_export.paths.output_dir

    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1

    HydraConfig().set_config(cfg_train)
    train(cfg_train)

    ckpt_path = tmp_path / "checkpoints" / "last.ckpt"
    assert ckpt_path.exists()

    with open_dict(cfg_export):
        cfg_export.ckpt_path = str(ckpt_path)

    HydraConfig().set_config(cfg_export)
    metric_dict, object_dict = export(cfg_export)

    output_path = Path(cfg_export.output_path)
    assert output_path.exists()
    onnx.checker.check_model(str(output_path))
    assert float(metric_dict["max_abs_diff"]) < 1e-4

    export_module = object_dict["export_module"]
    assert isinstance(export_module, nn.Module)
    export_module.eval()

    generator = torch.Generator().manual_seed(0)
    batch_input = torch.randn(4, 1, 28, 28, generator=generator)
    with torch.no_grad():
        expected_output = export_module(batch_input)

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_outputs = session.run(None, {input_name: batch_input.numpy()})
    ort_output = torch.from_numpy(np.asarray(ort_outputs[0]))

    assert ort_output.shape == (4, 10)
    assert torch.allclose(ort_output, expected_output, atol=1e-4)


def test_verify_onnx_model_rejects_non_finite_output(tmp_path: Path) -> None:
    """Raise ValueError when PyTorch or ONNX Runtime outputs contain NaN."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")

    module = _NaNOutputModule().eval()
    dummy_input = torch.ones(1, 4)
    onnx_path = tmp_path / "nan_model.onnx"
    torch.onnx.export(
        module,
        (dummy_input,),
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=18,
        external_data=False,
    )

    with pytest.raises(ValueError, match=r"(?i)non-finite|nan|finite|verification"):
        _verify_onnx_model(
            export_module=module,
            output_path=onnx_path,
            test_inputs=[dummy_input],
            input_name="input",
            atol=1e-4,
        )


@pytest.mark.parametrize("ckpt_path", [None, ""])
def test_export_requires_ckpt_path(cfg_export: DictConfig, ckpt_path: str | None) -> None:
    """Raise ValueError when ONNX export is invoked without a checkpoint path."""
    with open_dict(cfg_export):
        cfg_export.ckpt_path = ckpt_path

    HydraConfig().set_config(cfg_export)
    with pytest.raises(ValueError, match="ckpt_path"):
        export(cfg_export)


def test_export_cli_subprocess(tmp_path: Path, cfg_train: DictConfig) -> None:
    """Run the export CLI in a fresh subprocess against a saved checkpoint."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    with open_dict(cfg_train):
        cfg_train.trainer.max_epochs = 1

    HydraConfig().set_config(cfg_train)
    train(cfg_train)

    ckpt_path = tmp_path / "checkpoints" / "last.ckpt"
    assert ckpt_path.exists()

    export_dir = tmp_path / "export_cli"
    output_path = export_dir / "model.onnx"
    run_command([
        "-m",
        "lightning_hydra_template.export",
        f"ckpt_path={ckpt_path}",
        f"paths.log_dir={export_dir}",
        f"hydra.run.dir={export_dir}",
        f"output_path={output_path}",
        "extras.print_config=false",
        "extras.enforce_tags=false",
    ])

    assert output_path.exists()
