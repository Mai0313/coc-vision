from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any
from pathlib import Path
import importlib
import importlib.util

import hydra
import torch
from torch import nn
from timm.utils import reparameterize_model

from coc_vision.utils import RankedLogger, extras, task_wrapper, setup_project_root

if TYPE_CHECKING:
    from types import ModuleType
    from collections.abc import Iterable, Sequence

    from lightning import LightningModule, LightningDataModule
    from omegaconf import DictConfig

_PROJECT_ROOT = setup_project_root(__file__)
_CONFIG_DIR = str(_PROJECT_ROOT / "configs")

_ONNX_EXTRA_MSG = (
    "ONNX export requires the optional 'onnx' extra: uv sync --extra <cpu|cu132> --extra onnx"
)

log = RankedLogger(__name__, rank_zero_only=True)


def _import_onnx() -> ModuleType:
    """Lazily import `onnx` and verify `onnxscript` is installed.

    Returns:
        The imported `onnx` module.

    Raises:
        ImportError: If `onnx` or `onnxscript` is not installed.
    """
    try:
        onnx = importlib.import_module("onnx")
    except ImportError as exc:
        raise ImportError(_ONNX_EXTRA_MSG) from exc
    if importlib.util.find_spec("onnxscript") is None:
        raise ImportError(_ONNX_EXTRA_MSG)
    return onnx


def _is_detections(outputs: Sequence[torch.Tensor]) -> bool:
    """Return whether `outputs` has the `(boxes, scores, class_logits)` shape of `DetectNet`."""
    return (
        len(outputs) == 3
        and outputs[0].ndim == 3
        and outputs[0].shape[-1] == 4
        and outputs[1].ndim == 2
        and outputs[2].ndim == 3
        and outputs[0].shape[:2] == outputs[1].shape == outputs[2].shape[:2]
    )


def _align_detections(
    torch_outputs: list[torch.Tensor], ort_outputs: list[torch.Tensor], atol: float
) -> list[torch.Tensor]:
    """Reorder ONNX Runtime's detection rows within tied-score groups to match PyTorch.

    When two detections share the same or nearly the same score, PyTorch `topk` and ONNX Runtime `TopK` can return them in opposite order. Only mismatched rows on samples whose score vector already agrees within `atol` are matched one-to-one, so unsorted scores, dropped rows or genuine numerical drift still fail verification.
    """
    if not (
        _is_detections(torch_outputs)
        and _is_detections(ort_outputs)
        and all(t.shape == o.shape for t, o in zip(torch_outputs, ort_outputs, strict=True))
    ):
        return ort_outputs
    tb, ts, tc = torch_outputs
    if not tb.shape[1] or not tc.shape[2]:
        return ort_outputs
    ob, os_, oc = (t.clone() for t in ort_outputs)
    for i in range(tb.shape[0]):
        if float((ts[i] - os_[i]).abs().max().item()) > atol:
            continue
        row_diff = torch.maximum(
            (tb[i] - ob[i]).abs().amax(dim=-1),
            torch.maximum((ts[i] - os_[i]).abs(), (tc[i] - oc[i]).abs().amax(dim=-1)),
        )
        mismatched = torch.nonzero(row_diff > atol, as_tuple=False).flatten().tolist()
        if len(mismatched) < 2:
            continue
        unused = list(mismatched)
        perm = list(range(tb.shape[1]))
        for r in mismatched:
            cand = torch.tensor(unused, dtype=torch.long)
            d = torch.maximum(
                (tb[i, r] - ob[i, cand]).abs().amax(dim=-1),
                torch.maximum(
                    (ts[i, r] - os_[i, cand]).abs(), (tc[i, r] - oc[i, cand]).abs().amax(dim=-1)
                ),
            )
            perm[r] = unused.pop(int(d.argmin().item()))
        idx = torch.tensor(perm, dtype=torch.long)
        ob[i], os_[i], oc[i] = ob[i, idx], os_[i, idx], oc[i, idx]
    return [ob, os_, oc]


def _verify_onnx_model(
    export_module: nn.Module,
    output_path: Path,
    test_inputs: Iterable[torch.Tensor],
    input_name: str,
    atol: float,
) -> dict[str, float] | None:
    """Verify numerical parity between PyTorch and ONNX Runtime outputs.

    Args:
        export_module: Exported PyTorch module in eval mode.
        output_path: Path to the exported `.onnx` file.
        test_inputs: Input tensors to compare across PyTorch and ONNX Runtime.
        input_name: Name of the ONNX input tensor.
        atol: Maximum allowed absolute difference between PyTorch and ONNX Runtime outputs.

    Returns:
        `max_abs_diff` across checked inputs and every output, the number of `samples` checked and, for a single `(batch, classes)` output, the share of samples whose `argmax` agrees (`argmax_agreement`); `None` if `onnxruntime` is not installed.

    Raises:
        ValueError: If `max_abs_diff` exceeds `atol`.
    """
    try:
        ort = importlib.import_module("onnxruntime")
    except ImportError:
        log.warning("onnxruntime is not installed; skipping numerical verification.")
        return None

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])

    max_abs_diff = 0.0
    samples = agree = 0
    for test_input in test_inputs:
        with torch.no_grad():
            torch_outputs = export_module(test_input)
        if isinstance(torch_outputs, torch.Tensor):
            torch_outputs = (torch_outputs,)
        ort_outputs = session.run(None, {input_name: test_input.detach().cpu().numpy()})
        torch_tensors = [t.detach().cpu() for t in torch_outputs]
        ort_tensors = [torch.from_numpy(a) for a in ort_outputs]
        for torch_output, ort_output in zip(torch_tensors, ort_tensors, strict=True):
            if not (torch.isfinite(torch_output).all() and torch.isfinite(ort_output).all()):
                msg = "ONNX numerical verification failed: non-finite values detected in outputs."
                raise ValueError(msg)
        ort_tensors = _align_detections(torch_tensors, ort_tensors, atol)
        for torch_output, ort_output in zip(torch_tensors, ort_tensors, strict=True):
            diff = float((torch_output - ort_output).abs().max().item())
            if not math.isfinite(diff) or diff > atol:
                msg = (
                    f"ONNX numerical verification failed: max_abs_diff={diff:.6e} "
                    f"exceeds atol={atol:.6e}."
                )
                raise ValueError(msg)
            max_abs_diff = max(max_abs_diff, diff)
        first, ort_first = torch_tensors[0], ort_tensors[0]
        samples += int(first.shape[0]) if first.ndim else 1
        if len(torch_tensors) == 1 and first.ndim == 2:
            agree += int((first.argmax(dim=1) == ort_first.argmax(dim=1)).sum())

    result = {"max_abs_diff": max_abs_diff, "samples": float(samples)}
    if agree:
        result["argmax_agreement"] = agree / samples
    log.info(f"ONNX numerical verification passed ({result})")
    return result


def _write_labels(model: LightningModule, output_path: Path) -> Path | None:
    """Write the module's label map beside the exported model.

    The map is saved again from the module as configured, which the graph was traced from, so a decoding setting such as the score threshold follows the config rather than the training run.

    Args:
        model: Module whose checkpoint's label map is already restored.
        output_path: Path to the exported `.onnx` file.

    Returns:
        Path to the `.labels.json` file, or `None` if the module keeps no label map.
    """
    saved: dict[str, Any] = {}
    model.on_save_checkpoint(saved)
    if saved.get("labels") is None:
        return None
    labels_path = output_path.with_suffix(".labels.json")
    labels_path.write_text(
        json.dumps(saved["labels"], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log.info(f"Wrote the label map to <{labels_path}>")
    return labels_path


def _resolve_io_spec(
    cfg: DictConfig, export_module: nn.Module
) -> tuple[tuple[int, ...], list[str]]:
    """Derive ONNX input shape and output names from config defaults and module metadata."""
    input_shape = tuple(int(d) for d in cfg.input_shape)
    if (
        input_shape == (1, 1, 28, 28)
        and cfg.get("data")
        and cfg.data.get("image_size") is not None
    ):
        input_shape = (1, 3, int(cfg.data.image_size[0]), int(cfg.data.image_size[1]))
    output_names = list(cfg.output_names)
    module_outputs = getattr(export_module, "output_names", None)
    if output_names == ["output"] and isinstance(module_outputs, tuple | list):
        output_names = [str(name) for name in module_outputs]
    return input_shape, output_names


@task_wrapper
def export(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Export a Lightning checkpoint to ONNX and optionally verify numerical parity.

    Args:
        cfg: A DictConfig configuration composed by Hydra.

    Returns:
        A tuple of `(metric_dict, object_dict)` with verification metrics and exported objects.

    Raises:
        ValueError: If `cfg.ckpt_path` is missing, the checkpoint is malformed, or ONNX
            verification fails.
        ImportError: If optional ONNX export dependencies are not installed.
    """
    if not cfg.ckpt_path:
        msg = "ckpt_path must be provided for export."
        raise ValueError(msg)

    onnx = _import_onnx()

    log.info(f"Instantiating model <{cfg.model['_target_']}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info(f"Loading checkpoint from <{cfg.ckpt_path}>")
    checkpoint = torch.load(cfg.ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        msg = f"Invalid checkpoint format at {cfg.ckpt_path}: expected a dict with 'state_dict'."
        raise ValueError(msg)
    model.load_state_dict(checkpoint["state_dict"])
    model.on_load_checkpoint(checkpoint)
    model.eval()

    net = getattr(model, "net", None)
    export_module: nn.Module = (
        net if cfg.get("export_net_only", True) and isinstance(net, nn.Module) else model
    )
    export_module.eval()
    export_module = reparameterize_model(export_module, inplace=False).eval()

    input_shape, output_names = _resolve_io_spec(cfg, export_module)
    dummy_input = torch.randn(*input_shape)

    output_path = Path(cfg.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dynamic_batch = bool(cfg.get("dynamic_batch", True))
    dynamic_shapes = ({0: torch.export.Dim.DYNAMIC},) if dynamic_batch else None
    input_names = list(cfg.input_names)
    opset_version = int(cfg.opset_version)

    log.info(f"Exporting ONNX model to <{output_path}> (opset={opset_version})")
    torch.onnx.export(
        export_module,
        (dummy_input,),
        str(output_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=opset_version,
        dynamic_shapes=dynamic_shapes,
        external_data=False,
    )

    onnx.checker.check_model(str(output_path))
    log.info(f"Validated ONNX model at <{output_path}>")

    labels_path = _write_labels(model, output_path)

    verification: dict[str, float] | None = None
    if cfg.get("verify", True):
        test_inputs: Iterable[torch.Tensor]
        if cfg.get("data"):
            log.info(f"Verifying on the test set of <{cfg.data['_target_']}>")
            datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)
            datamodule.setup("test")
            test_inputs = (
                batch[0] if isinstance(batch, list | tuple) else batch
                for batch in datamodule.test_dataloader()
            )
        else:
            test_inputs = [dummy_input]
            if dynamic_batch and dummy_input.ndim > 0:
                test_inputs.append(torch.randn(2, *dummy_input.shape[1:]))
        verification = _verify_onnx_model(
            export_module=export_module,
            output_path=output_path,
            test_inputs=test_inputs,
            input_name=input_names[0],
            atol=float(cfg.get("verify_atol", 1e-4)),
        )

    object_dict: dict[str, Any] = {
        "cfg": cfg,
        "model": model,
        "export_module": export_module,
        "output_path": str(output_path),
        "labels_path": str(labels_path) if labels_path else None,
    }
    metric_dict: dict[str, Any] = {"max_abs_diff": None, **(verification or {})}

    return metric_dict, object_dict


@hydra.main(config_path=_CONFIG_DIR, config_name="export.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for ONNX export.

    Args:
        cfg: A DictConfig configuration composed by Hydra.
    """
    extras(cfg)

    export(cfg)


if __name__ == "__main__":
    main()
