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
from coc_vision.predict import predict


def _compose(name: str, overrides: list[str], coc_screens_dir: Path, out: Path) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize(config_path="../configs"):
        cfg = compose(config_name=name, return_hydra_config=True, overrides=overrides)
    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.coc_data_dir = str(coc_screens_dir)
        cfg.paths.output_dir = str(out)
        cfg.paths.log_dir = str(out)
        cfg.model.num_classes = 10
        cfg.model.net.pretrained = False
        if "data" in cfg:
            cfg.data.image_size = [160, 288]
            cfg.data.train_size = 8
            cfg.data.val_size = 4
            cfg.data.batch_size = 4
            cfg.data.num_workers = 0
            cfg.data.pin_memory = False
        if "trainer" in cfg:
            cfg.trainer.max_epochs = 1
            cfg.trainer.accelerator = "cpu"
            cfg.trainer.devices = 1
            cfg.trainer.precision = 32
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None
    return cfg


def test_unit_icon_detector_train_evaluate_predict_export(
    tmp_path: Path, coc_screens_dir: Path
) -> None:
    """Train on synthetic screens, test on the labelled battle and menu screens, then evaluate, predict and export."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")

    cfg = _compose("train.yaml", ["experiment=unit_icons"], coc_screens_dir, tmp_path)
    HydraConfig().set_config(cfg)
    metric_dict, _ = train(cfg)
    assert {"test/map50", "test/right", "test/missed", "test/false"} <= set(metric_dict)
    report = json.loads((tmp_path / "detect_report.json").read_text(encoding="utf-8"))
    # Four battle cards and one menu tile have a known unit; boxes of no known unit are not counted.
    assert report["frames"] == 3
    assert report["boxes"] == 5
    assert report["right"] + report["wrong"] + report["missed"] == 5
    assert sum(u["boxes"] for u in report["per_unit"]) == 5
    assert {k: v["boxes"] for k, v in report["screens"].items()} == {"army": 1, "battle": 4}
    assert {k: v["boxes"] for k, v in report["styles"].items()} == {"battle": 4, "tile": 1}
    assert len(report["missed_boxes"]) == report["missed"]
    assert len(report["false_boxes"]) == report["false"]
    assert (tmp_path / "detect_review.png").is_file()
    ckpt = tmp_path / "checkpoints" / "last.ckpt"

    eval_dir = tmp_path / "eval"
    cfg_eval = _compose(
        "eval.yaml",
        ["data=unit_icons", "model=detect", f"ckpt_path={ckpt}"],
        coc_screens_dir,
        eval_dir,
    )
    HydraConfig().set_config(cfg_eval)
    eval_metrics, _ = evaluate(cfg_eval)
    assert float(eval_metrics["test/map50"]) == pytest.approx(float(metric_dict["test/map50"]))

    predict_dir = tmp_path / "predict"
    cfg_predict = _compose(
        "predict.yaml",
        ["data=unit_icons", "model=detect", f"ckpt_path={ckpt}"],
        coc_screens_dir,
        predict_dir,
    )
    with open_dict(cfg_predict):
        cfg_predict.output_path = str(predict_dir / "predictions.pt")
    HydraConfig().set_config(cfg_predict)
    predict(cfg_predict)
    detections = json.loads((predict_dir / "detections.json").read_text(encoding="utf-8"))
    assert [d["frame"] for d in detections] == ["screen-day", "screen-night"]
    assert [d["world"] for d in detections] == ["day", "night"]
    assert detections[0]["size"] == [1600, 900]
    assert sorted(p.name for p in (predict_dir / "predictions").iterdir()) == [
        "screen-day.png",
        "screen-night.png",
    ]

    export_dir = tmp_path / "export"
    cfg_export = _compose(
        "export.yaml",
        [
            "data=unit_icons",
            "model=detect",
            f"ckpt_path={ckpt}",
            "input_shape=[1,3,160,288]",
            "output_names=[boxes,scores,class_logits]",
        ],
        coc_screens_dir,
        export_dir,
    )
    with open_dict(cfg_export):
        cfg_export.output_path = str(export_dir / "detect.onnx")
        # Differs from the training run's threshold, which the label file must not keep.
        cfg_export.model.score_threshold = 0.9
    HydraConfig().set_config(cfg_export)
    export_metrics, objects = export(cfg_export)
    assert export_metrics["samples"] == 3
    labels = json.loads((export_dir / "detect.labels.json").read_text(encoding="utf-8"))
    assert objects["labels_path"] == str(export_dir / "detect.labels.json")
    assert len(labels["classes"]) == 10
    assert labels["input"]["width"] == 288
    assert labels["output"]["max_detections"] == 100
    assert labels["output"]["score_threshold"] == 0.9


def test_village_detector_trains_on_villages_and_scores_buildings_apart(
    tmp_path: Path, coc_village_dir: Path
) -> None:
    """Train with building classes after the units, test units and buildings each on their own screens, and export a label map that lists both."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")

    cfg = _compose("train.yaml", ["experiment=village"], coc_village_dir, tmp_path)
    with open_dict(cfg):
        cfg.model.num_classes = 14
    HydraConfig().set_config(cfg)
    train(cfg)
    report = json.loads((tmp_path / "detect_report.json").read_text(encoding="utf-8"))
    assert report["screens"]["village"]["boxes"] == 1
    assert report["screens"]["battle"]["boxes"] == 4
    assert report["styles"]["4x4"]["boxes"] == 1
    assert report["building_types"]["boxes"] == 1

    export_dir = tmp_path / "export"
    cfg_export = _compose(
        "export.yaml",
        [
            "data=village",
            "model=detect_village",
            f"ckpt_path={tmp_path / 'checkpoints' / 'last.ckpt'}",
            "input_shape=[1,3,160,288]",
            "output_names=[boxes,scores,class_logits]",
        ],
        coc_village_dir,
        export_dir,
    )
    with open_dict(cfg_export):
        cfg_export.model.num_classes = 14
        cfg_export.output_path = str(export_dir / "village.onnx")
    HydraConfig().set_config(cfg_export)
    export(cfg_export)
    labels = json.loads((export_dir / "village.labels.json").read_text(encoding="utf-8"))
    assert [c["kind"] for c in labels["classes"]][-4:] == ["building"] * 4
    assert labels["output"]["max_detections"] == 300
