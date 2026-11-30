import json
from typing import Any, ClassVar
from pathlib import Path

from PIL import Image
from hydra import compose, initialize
import numpy as np
import torch
import pytest
from omegaconf import DictConfig, open_dict
import rootutils
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig

from coc_vision.train import train
from coc_vision.pseudo_label import write_split, exam_screens, label_screens
from coc_vision.data.screen_file_datamodule import ScreenFileDataModule
from coc_vision.data.components.screen_files import ScreenFiles, MixedBatches
from coc_vision.models.components.box_metrics import Frame

_CLASSES = [
    {"key": "day/Barbarian", "world": "day", "en": "Barbarian", "kind": "unit"},
    {
        "key": "day/Cannon_3",
        "world": "day",
        "en": "Cannon",
        "class_id": "Cannon_3",
        "kind": "building",
        "footprint": [3, 3],
    },
]


def _write_set(folder: Path, size: tuple[int, int], screens: list[dict[str, Any]]) -> Path:
    (folder / "frames").mkdir(parents=True)
    for s in screens:
        Image.new("RGB", size, (90, 150, 60)).save(folder / "frames" / s["file"])
    (folder / "labels.json").write_text(json.dumps({"screens": screens}), encoding="utf-8")
    return folder


def test_a_box_names_its_class_by_key_or_by_name_and_one_with_neither_is_ignored(
    tmp_path: Path,
) -> None:
    """Boxes become fractions of their own file's size; a null or unknown unit is a box nobody is charged for."""
    boxes = [
        {"box": [100, 50, 200, 150], "unit": "Cannon_3", "key": "day/Cannon_3", "style": "3x3"},
        {"box": [0, 0, 50, 50], "unit": "Barbarian", "style": "battle"},
        {"box": [300, 300, 400, 400], "unit": None, "key": None, "style": "ignore"},
        {"box": [10, 10, 20, 20], "unit": "Goblin", "style": "battle"},
    ]
    folder = _write_set(
        tmp_path / "set",
        (400, 400),
        [{"file": "a.png", "screen": "village", "world": "day", "boxes": boxes}],
    )
    image, target, world, meta = ScreenFiles(folder, _CLASSES, (90, 160), scope="buildings")[0]
    assert image.shape == (3, 90, 160)
    assert target["labels"].tolist() == [1, 0, -1, -1]
    assert target["boxes"][0].tolist() == pytest.approx([0.25, 0.125, 0.5, 0.375])
    assert world == 0
    assert meta["scope"] == "buildings"
    assert meta["size"] == (400, 400)


def test_a_key_the_label_map_lacks_is_refused(tmp_path: Path) -> None:
    """A synthetic set drawn for other classes is not read as if it matched."""
    boxes = [{"box": [0, 0, 10, 10], "unit": "Mortar_1", "key": "day/Mortar_1", "style": "3x3"}]
    folder = _write_set(
        tmp_path / "set",
        (64, 36),
        [{"file": "a.jpg", "screen": "battle", "world": "day", "boxes": boxes}],
    )
    with pytest.raises(KeyError, match="day/Mortar_1"):
        ScreenFiles(folder, _CLASSES, (36, 64))


class _FixedRng:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def uniform(self, low: float, high: float) -> float:
        return self.values.pop(0)


def test_a_crop_moves_the_boxes_and_ignores_those_it_cuts_by_half(tmp_path: Path) -> None:
    """At zoom 2 from the corner a box inside doubles, one cut to a quarter is ignored, and one outside is gone."""
    folder = _write_set(
        tmp_path / "set",
        (100, 100),
        [{"file": "a.png", "screen": "village", "world": "day", "boxes": []}],
    )
    screens = ScreenFiles(folder, _CLASSES, (100, 100), augment=True, zoom=2.0)
    image = Image.new("RGB", (100, 100))
    boxes = np.asarray([[10, 10, 30, 30], [40, 40, 60, 60], [80, 80, 90, 90]], np.float32)
    rng = _FixedRng([2.0, 0.0, 0.0])
    image, moved, labels = screens._crop(image, boxes, np.asarray([1, 1, 0]), rng)  # ty: ignore[invalid-argument-type]
    assert image.size == (100, 100)
    assert moved.tolist() == [[20, 20, 60, 60], [80, 80, 100, 100]]
    assert labels.tolist() == [1, -1]


def test_each_batch_takes_its_share_from_the_second_dataset() -> None:
    """The first dataset is gone through once; the second fills its share of every batch, each item about equally often."""
    sampler = MixedBatches(10, 3, batch_size=4, second_share=0.5)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 5
    firsts = [i for b in batches for i in b if i < 10]
    seconds = [i for b in batches for i in b if i >= 10]
    assert all(sum(i >= 10 for i in b) == 2 for b in batches)
    assert sorted(firsts) == list(range(10))
    counts = [seconds.count(i) for i in (10, 11, 12)]
    assert max(counts) - min(counts) <= 1
    assert [len(b) for b in MixedBatches(10, 0, batch_size=4, second_share=0.3)] == [4, 4]


def test_the_datamodule_refuses_a_folder_among_the_exams(coc_village_dir: Path) -> None:
    """No exam is trained on or chooses a checkpoint."""
    with pytest.raises(ValueError, match="never trained on"):
        ScreenFileDataModule(
            icons_dir=str(coc_village_dir / "art" / "icons" / "19.32.4"),
            buildings_dir=str(coc_village_dir / "art" / "buildings" / "19.32.4"),
            synthetic_dirs=[],
            val_dir=str(coc_village_dir / "exams" / "villages"),
            exams_dir=str(coc_village_dir / "exams"),
        )


def test_an_exam_is_found_by_name_or_by_content(tmp_path: Path) -> None:
    """A screen that is an exam under another name, or shares an exam's name, is caught."""
    exams = tmp_path / "exams" / "villages" / "frames"
    exams.mkdir(parents=True)
    Image.new("RGB", (32, 18), (1, 2, 3)).save(exams / "exam.png")
    scout = tmp_path / "scout"
    scout.mkdir()
    (scout / "copy.png").write_bytes((exams / "exam.png").read_bytes())
    Image.new("RGB", (32, 18), (9, 9, 9)).save(scout / "exam.png")
    Image.new("RGB", (32, 18), (4, 5, 6)).save(scout / "fresh.png")
    found = exam_screens(sorted(scout.glob("*.png")), tmp_path / "exams")
    assert sorted(p.name for p in found) == ["copy.png", "exam.png"]


class _Model:
    """Stands in for a detector: one screen, four detections at fixed scores."""

    labels: ClassVar[dict[str, Any]] = {"classes": _CLASSES}

    def parameters(self):  # noqa: ANN202
        return iter([torch.zeros(1)])

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        centres = torch.tensor([[0.9, 0.9, 0.5, 0.9, 0.9, 0.0]]).expand(len(images), -1)
        return torch.zeros(len(images), 6, 4), centres, torch.zeros(len(images), 6, 2)

    def _frames_of(self, decoded: tuple[torch.Tensor, ...], batch: tuple[Any, ...]) -> list[Frame]:
        boxes = torch.tensor([
            [100.0, 100, 160, 150],  # a building at 0.8: a label
            [300, 300, 360, 350],  # a building at 0.5: ignored
            [500, 100, 560, 150],  # a building at 0.1 with a centre score of 0.5: ignored
            [600, 100, 660, 150],  # a unit at 0.9: ignored
            [700, 800, 760, 850],  # a building at 0.9 in the card row: left out
        ])
        return [
            Frame(
                id=m["id"],
                size=m["size"],
                gt_boxes=torch.zeros(0, 4),
                gt_labels=torch.zeros(0, dtype=torch.long),
                boxes=boxes,
                labels=torch.tensor([1, 1, 1, 0, 1]),
                scores=torch.tensor([0.8, 0.5, 0.1, 0.9, 0.9]),
            )
            for m in batch[3]
        ]


def test_confident_buildings_become_labels_and_the_rest_ignore_regions(tmp_path: Path) -> None:
    """A building at 0.7 or above is labelled; an uncertain detection, a unit picture and the card row are ignored."""
    path = tmp_path / "scout.png"
    Image.new("RGB", (1600, 900)).save(path)
    (screen,) = label_screens(
        _Model(),  # ty: ignore[invalid-argument-type]
        [path],
        (36, 64),
        keep_score=0.7,
        ignore_score=0.3,
        ignore_regions=[[0, 728, 1600, 900]],
    )
    assert screen["file"] == "scout.png"
    assert [(b["unit"], b["style"]) for b in screen["boxes"]] == [
        ("Cannon_3", "3x3"),
        (None, "ignore"),
        (None, "ignore"),
        (None, "ignore"),
        (None, "ignore"),
    ]
    assert screen["boxes"][0]["key"] == "day/Cannon_3"
    assert screen["boxes"][-1]["box"] == [0, 728, 1600, 900]


def test_the_split_keeps_its_count_apart(tmp_path: Path) -> None:
    """`val_count` screens go to val/, the rest to train/, each with its file."""
    sources = {}
    for k in range(5):
        sources[f"{k}.png"] = tmp_path / f"{k}.png"
        Image.new("RGB", (8, 8)).save(sources[f"{k}.png"])
    screens = [{"file": f, "screen": "village", "world": "day", "boxes": []} for f in sources]
    counts = write_split(screens, sources, tmp_path / "out", val_count=2, seed=0)
    assert counts == {"val": 2, "train": 3}
    val = json.loads((tmp_path / "out" / "val" / "labels.json").read_text(encoding="utf-8"))
    train_ = json.loads((tmp_path / "out" / "train" / "labels.json").read_text(encoding="utf-8"))
    names = {s["file"] for s in val["screens"]} | {s["file"] for s in train_["screens"]}
    assert names == set(sources)
    assert all((tmp_path / "out" / "val" / "frames" / s["file"]).is_file() for s in val["screens"])


def _compose(overrides: list[str], root: Path, out: Path) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize(config_path="../configs"):
        cfg = compose(config_name="train.yaml", return_hydra_config=True, overrides=overrides)
    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.coc_data_dir = str(root)
        cfg.paths.output_dir = str(out)
        cfg.paths.log_dir = str(out)
        cfg.model.net.pretrained = False
        cfg.model.init_weights = None
        cfg.data.image_size = [160, 288]
        cfg.data.batch_size = 4
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.trainer.max_epochs = 1
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.precision = 32
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.logger = None
    return cfg


def test_v2b_trains_on_files_and_chooses_on_real_screens(
    tmp_path: Path, coc_village_dir: Path
) -> None:
    """Train from a synthetic set and labelled real screens with their ignore regions, validating on real screens, then start a second run from its weights."""
    hall = "Town_Hall_1"
    synthetic = [
        {
            "file": f"{k:06d}.jpg",
            "screen": "battle",
            "world": "day",
            "boxes": [
                {"box": [400, 200, 470, 260], "unit": hall, "key": f"day/{hall}", "style": "4x4"}
            ],
        }
        for k in range(6)
    ]
    real = [
        {
            "file": f"scout-{k}.png",
            "screen": "village",
            "world": "day",
            "boxes": [
                {"box": [700, 300, 804, 378], "unit": hall, "key": f"day/{hall}", "style": "4x4"},
                {"box": [0, 728, 1600, 900], "unit": None, "key": None, "style": "ignore"},
            ],
        }
        for k in range(3)
    ]
    _write_set(tmp_path / "synthetic" / "set-a", (1024, 576), synthetic)
    _write_set(tmp_path / "pseudo" / "train", (1600, 900), real)
    _write_set(tmp_path / "pseudo" / "val", (1600, 900), real[:2])
    overrides = [
        "experiment=village_v2b",
        f"data.synthetic_dirs=[{(tmp_path / 'synthetic' / 'set-a').as_posix()}]",
        f"data.real_dir={(tmp_path / 'pseudo' / 'train').as_posix()}",
        f"data.val_dir={(tmp_path / 'pseudo' / 'val').as_posix()}",
    ]
    out = tmp_path / "run"
    cfg = _compose(overrides, coc_village_dir, out)
    with open_dict(cfg):
        cfg.model.num_classes = 14
    assert cfg.test is False
    HydraConfig().set_config(cfg)
    metric_dict, objects = train(cfg)
    assert {"val/map50", "val/right"} <= set(metric_dict)
    assert len(objects["datamodule"].train_dataloader()) == 2  # 6 synthetic screens, 3 per batch
    last = out / "checkpoints" / "last.ckpt"
    assert last.is_file()

    again = _compose(overrides, coc_village_dir, tmp_path / "again")
    with open_dict(again):
        again.model.num_classes = 14
        again.model.init_weights = str(last)
        again.train = False
    HydraConfig().set_config(again)
    _, objects = train(again)
    start = torch.load(last, map_location="cpu", weights_only=True)["state_dict"]
    weights = objects["model"].state_dict()
    assert all(torch.equal(weights[k], v) for k, v in start.items())
