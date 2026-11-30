from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from torch import nn
import pytest
from omegaconf import DictConfig, open_dict
from hydra.core.hydra_config import HydraConfig

from coc_vision import export as export_mod
from coc_vision.train import train
from coc_vision.export import export, _verify_onnx_model

from tests.helpers.run_command import run_command


class _NaNOutputModule(nn.Module):
    """Minimal module returning NaN outputs to test non-finite ONNX verification."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * float("nan")


class _FixedDetectionsModule(nn.Module):
    """Minimal detector returning fixed `(boxes, scores, class_logits)` tensors."""

    def __init__(self, boxes: torch.Tensor, scores: torch.Tensor, logits: torch.Tensor) -> None:
        super().__init__()
        self.outputs = (boxes, scores, logits)

    def forward(self, _x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.outputs


def _patch_ort(monkeypatch: pytest.MonkeyPatch, ort_outputs: tuple[torch.Tensor, ...]) -> None:
    arrays = [t.numpy() for t in ort_outputs]

    class _FakeSession:
        def __init__(self, _path: str, providers: list[str]) -> None:
            self.providers = providers

        def run(self, _names: object, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return arrays

    fake_ort = SimpleNamespace(InferenceSession=_FakeSession)
    monkeypatch.setattr(export_mod.importlib, "import_module", lambda _name: fake_ort)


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


def test_verify_onnx_model_aligns_tied_detection_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allow swapped rows when detections have tied scores and identical boxes and logits."""
    boxes = torch.tensor([[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.0, 0.0, 0.0, 0.0]]])
    scores = torch.tensor([[0.95, 0.95, 0.0]])
    logits = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 0.0, 0.0]]])
    module = _FixedDetectionsModule(boxes, scores, logits).eval()

    swap = torch.tensor([1, 0, 2])
    _patch_ort(
        monkeypatch, (boxes[:, swap] + 1e-6, scores[:, swap] - 1e-6, logits[:, swap] + 1e-5)
    )

    result = _verify_onnx_model(
        export_module=module,
        output_path=tmp_path / "dummy.onnx",
        test_inputs=[torch.zeros(1, 3, 32, 32)],
        input_name="input",
        atol=1e-4,
    )
    assert result is not None
    assert result["max_abs_diff"] == pytest.approx(1e-5, abs=1e-6)
    assert result["samples"] == 1.0


@pytest.mark.parametrize(
    ("ort_boxes_idx", "ort_scores", "ort_logits_delta"),
    [
        # Swapped rows whose scores are not tied must fail.
        ([1, 0, 2], [[0.5, 0.9, 0.2]], 0.0),
        # Duplicating one tied row across three mismatched rows must fail after entering alignment.
        ([1, 0, 0], [[0.95, 0.95, 0.95]], 0.0),
        # Tied rows whose class logits drift past atol must fail.
        ([1, 0, 2], [[0.95, 0.95, 0.95]], 0.01),
    ],
)
def test_verify_onnx_model_rejects_mismatched_detections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ort_boxes_idx: list[int],
    ort_scores: list[list[float]],
    ort_logits_delta: float,
) -> None:
    """Still reject unsorted scores, duplicated rows or numerical drift beyond atol."""
    boxes = torch.tensor([[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.2, 0.5, 0.4, 0.9]]])
    scores = (
        torch.tensor([[0.95, 0.95, 0.95]])
        if ort_scores[0][0] == ort_scores[0][1]
        else torch.tensor([[0.9, 0.5, 0.2]])
    )
    logits = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
    module = _FixedDetectionsModule(boxes, scores, logits).eval()

    idx = torch.tensor(ort_boxes_idx)
    _patch_ort(
        monkeypatch, (boxes[:, idx], torch.tensor(ort_scores), logits[:, idx] + ort_logits_delta)
    )

    with pytest.raises(ValueError, match="exceeds atol"):
        _verify_onnx_model(
            export_module=module,
            output_path=tmp_path / "dummy.onnx",
            test_inputs=[torch.zeros(1, 3, 32, 32)],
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
        "coc_vision.export",
        f"ckpt_path={ckpt_path}",
        f"paths.log_dir={export_dir}",
        f"hydra.run.dir={export_dir}",
        f"output_path={output_path}",
        "extras.print_config=false",
        "extras.enforce_tags=false",
    ])

    assert output_path.exists()
