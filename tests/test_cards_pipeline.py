import json
from pathlib import Path

from hydra import compose, initialize
import pytest
from omegaconf import DictConfig, open_dict
import rootutils
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig

from coc_vision.eval import evaluate
from coc_vision.train import train
from coc_vision.export import export


def _compose(name: str, overrides: list[str], coc_data_dir: Path, out: Path) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize(config_path="../configs"):
        cfg = compose(config_name=name, return_hydra_config=True, overrides=overrides)
    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.coc_data_dir = str(coc_data_dir)
        cfg.paths.output_dir = str(out)
        cfg.paths.log_dir = str(out)
        cfg.model.num_classes = 10
        cfg.model.net.pretrained = False
        if "data" in cfg:
            cfg.data.image_size = [64, 48]
            cfg.data.batch_size = 4
            cfg.data.num_workers = 0
            cfg.data.pin_memory = False
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
    return cfg


def test_cards_train_evaluate_export(
    tmp_path: Path, cfg_cards: DictConfig, coc_data_dir: Path
) -> None:
    """Train on synthetic cards, test on the real ones, evaluate the checkpoint, export to ONNX."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")

    HydraConfig().set_config(cfg_cards)
    metric_dict, _ = train(cfg_cards)
    assert {"test/acc", "test/top3", "test/acc_any_world"} <= set(metric_dict)
    report = json.loads((tmp_path / "card_report.json").read_text(encoding="utf-8"))
    assert report["cards"] == 11
    assert len(report["per_unit"]) == 10
    assert len(report["wrong"]) == sum(c["count"] for c in report["confusions"])
    assert (tmp_path / "card_review.png").is_file()
    ckpt = tmp_path / "checkpoints" / "last.ckpt"
    assert ckpt.is_file()

    eval_dir = tmp_path / "eval"
    cfg_eval = _compose(
        "eval.yaml", ["data=cards", "model=cards", f"ckpt_path={ckpt}"], coc_data_dir, eval_dir
    )
    with open_dict(cfg_eval):
        cfg_eval.trainer.accelerator = "cpu"
        cfg_eval.logger = None
    HydraConfig().set_config(cfg_eval)
    eval_metrics, _ = evaluate(cfg_eval)
    assert float(eval_metrics["test/acc"]) == pytest.approx(float(metric_dict["test/acc"]))
    assert (eval_dir / "card_report.json").is_file()

    export_dir = tmp_path / "export"
    cfg_export = _compose(
        "export.yaml",
        ["data=cards", "model=cards", f"ckpt_path={ckpt}", "input_shape=[1,3,64,48]"],
        coc_data_dir,
        export_dir,
    )
    with open_dict(cfg_export):
        cfg_export.output_path = str(export_dir / "cards.onnx")
    HydraConfig().set_config(cfg_export)
    export_metrics, objects = export(cfg_export)
    assert export_metrics["samples"] == 11
    assert export_metrics["argmax_agreement"] == 1.0
    labels = json.loads((export_dir / "cards.labels.json").read_text(encoding="utf-8"))
    assert objects["labels_path"] == str(export_dir / "cards.labels.json")
    assert len(labels["classes"]) == 10
    assert labels["input"]["height"] == 64
