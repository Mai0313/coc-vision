import json
from typing import Any, ClassVar
from pathlib import Path

from PIL import Image
import hydra
from hydra import compose, initialize
import numpy as np
import torch
import pytest
from lightning import Trainer
from omegaconf import DictConfig, open_dict
import rootutils
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig

from coc_vision.eval import evaluate
from coc_vision.train import train
from coc_vision.export import export
from coc_vision.pseudo_label import (
    load_armies,
    write_split,
    exam_screens,
    pseudo_label,
    label_screens,
)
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


def _files(folder: Path, **kwargs: Any) -> ScreenFiles:  # noqa: ANN401
    return ScreenFiles(folder / "labels.json", folder / "frames", _CLASSES, (36, 64), **kwargs)


def _write_labels(
    root: Path, name: str, size: tuple[int, int], screens: list[dict[str, Any]], **lists: list[int]
) -> Path:
    """Write real screens under `raw/screens/<name>` and their labels and lists under `labels/<name>`; each list holds the screens at its indices."""
    (root / "raw" / "screens" / name).mkdir(parents=True)
    labelled = [{**s, "file": f"raw/screens/{name}/{s['file']}"} for s in screens]
    for s in labelled:
        Image.new("RGB", size, (90, 150, 60)).save(root / s["file"])
    folder = root / "labels" / name
    folder.mkdir(parents=True)
    (folder / "labels.json").write_text(json.dumps({"screens": labelled}), encoding="utf-8")
    for part, indices in lists.items():
        (folder / f"{part}.txt").write_text(
            "".join(labelled[i]["file"] + "\n" for i in indices), encoding="utf-8"
        )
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
    image, target, world, meta = ScreenFiles(
        folder / "labels.json", folder / "frames", _CLASSES, (90, 160), scope="buildings"
    )[0]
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
        _files(folder)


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
    screens = ScreenFiles(
        folder / "labels.json", folder / "frames", _CLASSES, (100, 100), augment=True, zoom=2.0
    )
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


def test_a_list_names_the_screens_its_labels_file_holds(tmp_path: Path) -> None:
    """Only the listed screens are read, in the list's order, from the folder their `file` is relative to."""
    screens = [
        {"file": f"{k}.png", "screen": "village", "world": "day", "boxes": []} for k in range(3)
    ]
    folder = _write_labels(tmp_path, "set", (64, 36), screens, val=[2, 0])
    listed = ScreenFiles(
        folder / "labels.json", tmp_path, _CLASSES, (36, 64), only=folder / "val.txt"
    )
    assert [i["path"] for i in listed.items] == [
        tmp_path / "raw" / "screens" / "set" / "2.png",
        tmp_path / "raw" / "screens" / "set" / "0.png",
    ]
    (folder / "val.txt").write_text("raw/screens/set/missing.png\n", encoding="utf-8")
    with pytest.raises(KeyError, match=r"missing\.png"):
        ScreenFiles(folder / "labels.json", tmp_path, _CLASSES, (36, 64), only=folder / "val.txt")


def _datamodule(
    root: Path, synthetic_dirs: list[str], val_lists: list[str]
) -> ScreenFileDataModule:
    return ScreenFileDataModule(
        icons_dir=str(root / "raw" / "art" / "icons" / "19.32.4"),
        buildings_dir=str(root / "raw" / "art" / "buildings" / "19.32.4"),
        data_root=str(root),
        synthetic_dirs=synthetic_dirs,
        val_lists=val_lists,
        eval_dir=str(root / "eval"),
    )


def test_nothing_under_eval_is_trained_on_or_chooses_a_checkpoint(
    coc_village_dir: Path, tmp_path: Path
) -> None:
    """A list or a synthetic set inside the test set is refused when the datamodule is made; a list naming a test screen is refused when it loads."""
    eval_labels = coc_village_dir / "eval" / "villages" / "labels.json"
    with pytest.raises(ValueError, match="trained on"):
        _datamodule(coc_village_dir, [], [str(eval_labels.parent / "val.txt")])
    with pytest.raises(ValueError, match="trained on"):
        _datamodule(coc_village_dir, [str(eval_labels.parent)], [])
    sneaky = _write_labels(
        coc_village_dir / "labels_sneaky",
        "set",
        (1600, 900),
        [{"file": "a.png", "screen": "village", "world": "day", "boxes": []}],
    )
    listed = json.loads((sneaky / "labels.json").read_text(encoding="utf-8"))
    listed["screens"][0]["file"] = "eval/villages/frames/village.png"
    (sneaky / "labels.json").write_text(json.dumps(listed), encoding="utf-8")
    (sneaky / "val.txt").write_text("eval/villages/frames/village.png\n", encoding="utf-8")
    empty = _write_set(tmp_path / "empty", (64, 36), [])
    dm = _datamodule(
        coc_village_dir, synthetic_dirs=[str(empty)], val_lists=[str(sneaky / "val.txt")]
    )
    with pytest.raises(ValueError, match="trained on"):
        dm.setup()


def test_an_exam_is_found_by_name_or_by_content(tmp_path: Path) -> None:
    """A screen that is an exam under another name, or shares an exam's name, is caught."""
    exams = tmp_path / "eval" / "villages" / "frames"
    exams.mkdir(parents=True)
    Image.new("RGB", (32, 18), (1, 2, 3)).save(exams / "exam.png")
    scout = tmp_path / "scout"
    scout.mkdir()
    (scout / "copy.png").write_bytes((exams / "exam.png").read_bytes())
    Image.new("RGB", (32, 18), (9, 9, 9)).save(scout / "exam.png")
    Image.new("RGB", (32, 18), (4, 5, 6)).save(scout / "fresh.png")
    found = exam_screens(sorted(scout.glob("*.png")), tmp_path / "eval")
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


def test_night_pseudo_labels_require_a_night_detector(tmp_path: Path) -> None:
    """Decode a tagged opening with night logits and keep the tag in the labels."""
    path = tmp_path / "opening.png"
    Image.new("RGB", (1600, 900)).save(path)
    (tmp_path / "worlds.tsv").write_text("opening\tnight\n", encoding="utf-8")
    with pytest.raises(ValueError, match="builder base"):
        label_screens(_Model(), [path], (36, 64), 0.7, 0.3, [])  # ty: ignore[invalid-argument-type]

    class NightModel(_Model):
        labels: ClassVar[dict[str, Any]] = {
            "classes": [
                _CLASSES[0],
                {
                    **_CLASSES[1],
                    "world": "night",
                    "key": "night/BB_Cannon_3",
                    "class_id": "BB_Cannon_3",
                },
            ]
        }

        def _frames_of(
            self, decoded: tuple[torch.Tensor, ...], batch: tuple[Any, ...]
        ) -> list[Frame]:
            assert batch[2].tolist() == [1]
            return super()._frames_of(decoded, batch)

    (screen,) = label_screens(NightModel(), [path], (36, 64), 0.7, 0.3, [])  # ty: ignore[invalid-argument-type]
    assert screen["world"] == "night"
    assert screen["boxes"][0]["key"] == "night/BB_Cannon_3"


def test_pseudo_label_reads_txt_lists_and_enforces_night_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pseudo_label` resolves `.txt` split lists, rejects night `army=true` and partial `val_count` before loading checkpoints, and writes frozen splits."""
    root = tmp_path / "coc"
    frames_dir = root / "raw" / "screens" / "night_batch"
    frames_dir.mkdir(parents=True)
    (root / "eval").mkdir(parents=True)
    for stem in ("s1", "s2"):
        Image.new("RGB", (64, 36)).save(frames_dir / f"{stem}.png")
    (frames_dir / "worlds.tsv").write_text("s1\tnight\ns2\tnight\n", encoding="utf-8")
    split_txt = root / "split.txt"
    split_txt.write_text(
        "raw/screens/night_batch/s1.png\nraw/screens/night_batch/s2.png\n", encoding="utf-8"
    )

    def _cfg(out_name: str, *, val_count: int = 0, army: bool = False) -> DictConfig:
        return DictConfig({
            "paths": {"coc_data_dir": str(root)},
            "frames": str(split_txt),
            "eval_dir": str(root / "eval"),
            "out_dir": str(root / "labels" / out_name),
            "ckpt_path": str(tmp_path / "missing.ckpt"),
            "val_count": val_count,
            "army": army,
            "keep_score": 0.7,
            "ignore_score": 0.3,
            "ignore_regions": [[0, 728, 1600, 900]],
            "batch_size": 2,
            "seed": 0,
            "data": {},
            "model": {},
        })

    # Partial night splits and army manifests fail before touching the checkpoint.
    with pytest.raises(ValueError, match="Keep both stages together"):
        pseudo_label(_cfg("partial", val_count=1))
    with pytest.raises(ValueError, match="Army manifests"):
        pseudo_label(_cfg("army_night", val_count=0, army=True))

    class _FakeData:
        image_size = (36, 64)

    class _FakeNightModel(_Model):
        labels: ClassVar[dict[str, Any]] = {
            "classes": [
                _CLASSES[0],
                {
                    **_CLASSES[1],
                    "world": "night",
                    "key": "night/BB_Cannon_3",
                    "class_id": "BB_Cannon_3",
                },
            ]
        }

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self._loaded = state

        def on_load_checkpoint(self, ckpt: dict[str, Any]) -> None:
            pass

        def eval(self) -> "_FakeNightModel":
            return self

        def to(self, _device: str) -> "_FakeNightModel":
            return self

    objs = iter([_FakeData(), _FakeNightModel()])
    monkeypatch.setattr(hydra.utils, "instantiate", lambda _cfg: next(objs))
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: {"state_dict": {}})

    record = pseudo_label(_cfg("frozen_train", val_count=0))
    out = root / "labels" / "frozen_train"
    assert record["screens"] == {"val": 0, "train": 2}
    assert record["labelled_boxes"] == 2
    listing = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert [s["file"] for s in listing["screens"]] == [
        "raw/screens/night_batch/s1.png",
        "raw/screens/night_batch/s2.png",
    ]
    assert all(s["world"] == "night" for s in listing["screens"])
    assert (out / "train.txt").read_text(encoding="utf-8").splitlines() == [
        "raw/screens/night_batch/s1.png",
        "raw/screens/night_batch/s2.png",
    ]
    assert (out / "val.txt").read_text(encoding="utf-8") == ""


def test_the_split_keeps_its_count_apart(tmp_path: Path) -> None:
    """`labels.json` holds every screen; `val.txt` lists `val_count` of them and `train.txt` the rest."""
    screens = [
        {"file": f"raw/screens/set/{k}.png", "screen": "village", "world": "day", "boxes": []}
        for k in range(5)
    ]
    counts = write_split(screens, tmp_path / "out", val_count=2, seed=0)
    assert counts == {"val": 2, "train": 3}
    listing = json.loads((tmp_path / "out" / "labels.json").read_text(encoding="utf-8"))
    assert [s["file"] for s in listing["screens"]] == [s["file"] for s in screens]
    val = (tmp_path / "out" / "val.txt").read_text(encoding="utf-8").splitlines()
    train_ = (tmp_path / "out" / "train.txt").read_text(encoding="utf-8").splitlines()
    assert len(val) == 2
    assert sorted(val + train_) == sorted(s["file"] for s in screens)
    assert not list((tmp_path / "out").rglob("*.png"))
    # The lists name screens the way a datamodule reads them: relative to the data folder.
    (tmp_path / "raw" / "screens" / "set").mkdir(parents=True)
    for k in range(5):
        Image.new("RGB", (8, 8)).save(tmp_path / "raw" / "screens" / "set" / f"{k}.png")
    train_files = ScreenFiles(
        tmp_path / "out" / "labels.json",
        tmp_path,
        _CLASSES,
        (8, 8),
        only=tmp_path / "out" / "train.txt",
    )
    assert len(train_files) == 3
    assert all(item["path"].is_file() for item in train_files.items)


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


def test_village_v2_trains_on_files_and_chooses_on_real_screens(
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
    labels = _write_labels(tmp_path, "scout", (1600, 900), real, train=[0, 1, 2], val=[0, 1])
    overrides = [
        "experiment=village_v2",
        f"data.synthetic_dirs=[{(tmp_path / 'synthetic' / 'set-a').as_posix()}]",
        f"data.train_lists=[{(labels / 'train.txt').as_posix()}]",
        f"data.val_lists=[{(labels / 'val.txt').as_posix()}]",
        f"data.data_root={tmp_path.as_posix()}",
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


def test_village_experiments_bind_matching_datasets_and_task_defaults(tmp_path: Path) -> None:
    """Dataset configs align with village generations and evaluate, export and pseudo_label compose cleanly from experiment=."""
    cfg = _compose(["experiment=village_v2"], tmp_path, tmp_path / "run")
    assert [Path(d) for d in cfg.data.synthetic_dirs] == [
        tmp_path / "synthetic" / "20261201_village_20k"
    ]
    labels = tmp_path / "labels" / "20261201_scout_pseudo-v1"
    assert [Path(f) for f in cfg.data.train_lists] == [labels / "train.txt"]
    assert [Path(f) for f in cfg.data.val_lists] == [labels / "val.txt"]
    assert Path(cfg.data.eval_dir) == tmp_path / "eval"
    other = _compose(
        ["experiment=village_v2", "data/dataset=village_v2"], tmp_path, tmp_path / "run"
    )
    assert other.data.synthetic_dirs == cfg.data.synthetic_dirs
    v3 = _compose(["experiment=village_v3"], tmp_path, tmp_path / "run")
    assert [Path(d) for d in v3.data.synthetic_dirs] == [
        tmp_path / "synthetic" / "20261201_village_20k"
    ]
    assert len(v3.data.train_lists) == 3
    assert len(v3.data.val_lists) == 3
    assert v3.model.optimizer.lr == 0.0002
    assert v3.model.net.decoupled is False
    v4 = _compose(["experiment=village_v4"], tmp_path, tmp_path / "run")
    assert [Path(d) for d in v4.data.synthetic_dirs] == [
        tmp_path / "synthetic" / "20261201_village_20k"
    ]
    assert len(v4.data.train_lists) == 3
    assert len(v4.data.val_lists) == 3
    assert v4.model.init_weights is None
    assert v4.model.net.detail_fusion is True
    assert v4.model.net.reparam_head is True

    v5 = _compose(["experiment=village_v5"], tmp_path, tmp_path / "run")
    assert [Path(d) for d in v5.data.synthetic_dirs] == [
        tmp_path / "synthetic" / "20261201_village_20k"
    ]
    assert len(v5.data.train_lists) == 3
    assert len(v5.data.val_lists) == 3
    assert v5.data.real_share == pytest.approx(0.45)
    assert v5.model.quality_focal is True
    assert v5.model.ciou_loss is True
    assert v5.model.ema_decay == pytest.approx(0.999)

    for cfg_name in ("eval.yaml", "export.yaml", "predict.yaml", "pseudo_label.yaml"):
        GlobalHydra.instance().clear()
        with initialize(config_path="../configs"):
            composed = compose(
                config_name=cfg_name, overrides=["experiment=village_v5", "ckpt_path=x.ckpt"]
            )
        assert composed.model.quality_focal is True
        assert composed.model.ciou_loss is True
        assert composed.model.ema_decay == pytest.approx(0.999)
        assert composed.model.net.detail_fusion is True

    GlobalHydra.instance().clear()
    with initialize(config_path="../configs"):
        pseudo = compose(
            config_name="pseudo_label.yaml",
            overrides=["experiment=village_v5", "ckpt_path=x.ckpt", "name=test"],
        )
    assert pseudo.task_name == "pseudo_label"
    assert pseudo.seed == 0
    assert pseudo.model.net.detail_fusion is True


def test_village_v5_lite_binds_pseudo_v5_and_task_defaults(tmp_path: Path) -> None:
    """`experiment=village_v5_lite` binds `village_v5_lite` data and lite hyperparameters across tasks."""
    lite = _compose(["experiment=village_v5_lite"], tmp_path, tmp_path / "run")
    assert [Path(d) for d in lite.data.synthetic_dirs] == [
        tmp_path / "synthetic" / "20261201_village_20k"
    ]
    assert len(lite.data.train_lists) == 3
    assert len(lite.data.val_lists) == 3
    assert all("pseudo-v5" in str(p) for p in lite.data.train_lists)
    assert lite.data.real_share == pytest.approx(0.45)
    assert lite.model.net.backbone == "mobilenetv4_conv_small.e2400_r224_in1k"
    assert lite.model.type_loss_weight == pytest.approx(0.30)
    assert lite.model.min_sigma_scale == pytest.approx(0.70)
    assert lite.model.quality_focal is True
    assert lite.model.ciou_loss is True
    assert lite.model.ema_decay == pytest.approx(0.999)

    GlobalHydra.instance().clear()
    with initialize(config_path="../configs"):
        raw_lite = compose(config_name="train.yaml", overrides=["experiment=village_v5_lite"])
    assert raw_lite.trainer.max_epochs == 12

    for cfg_name in ("eval.yaml", "export.yaml", "predict.yaml", "pseudo_label.yaml"):
        GlobalHydra.instance().clear()
        with initialize(config_path="../configs"):
            composed = compose(
                config_name=cfg_name, overrides=["experiment=village_v5_lite", "ckpt_path=x.ckpt"]
            )
        assert composed.model.net.backbone == "mobilenetv4_conv_small.e2400_r224_in1k"
        assert composed.model.quality_focal is True


def test_village_v6_and_v6_lite_bind_bubbles_and_task_defaults(tmp_path: Path) -> None:
    """`experiment=village_v6` and `village_v6_lite` bind 659 classes, `bubbles_dir`, and dataset splits across tasks."""
    v6 = _compose(["experiment=village_v6"], tmp_path, tmp_path / "run_v6")
    assert [Path(d) for d in v6.data.synthetic_dirs] == [
        tmp_path / "synthetic" / "20261203_village_v6_20k"
    ]
    assert Path(v6.data.bubbles_dir) == tmp_path / "raw" / "art" / "bubbles" / "19.32.4"
    assert v6.model.num_classes == 659
    assert v6.model.net.width == 160
    assert v6.model.anneal_epochs == 0

    lite = _compose(["experiment=village_v6_lite"], tmp_path, tmp_path / "run_v6_lite")
    assert [Path(d) for d in lite.data.synthetic_dirs] == [
        tmp_path / "synthetic" / "20261203_village_v6_20k"
    ]
    assert len(lite.data.train_lists) == 3
    assert all("pseudo-v6" in str(p) for p in lite.data.train_lists)
    assert lite.model.num_classes == 659
    assert lite.model.teacher_ckpt is None
    assert lite.model.distill_weight == pytest.approx(0.0)
    assert lite.model.net.backbone == "mobilenetv4_conv_small.e2400_r224_in1k"

    for cfg_name in ("eval.yaml", "export.yaml", "predict.yaml", "pseudo_label.yaml"):
        for exp_name in ("village_v6", "village_v6_lite"):
            GlobalHydra.instance().clear()
            with initialize(config_path="../configs"):
                composed = compose(
                    config_name=cfg_name, overrides=[f"experiment={exp_name}", "ckpt_path=x.ckpt"]
                )
            assert composed.model.num_classes == 659
            assert str(composed.data.bubbles_dir).endswith("raw/art/bubbles/19.32.4") or str(
                composed.data.bubbles_dir
            ).endswith(r"raw\art\bubbles\19.32.4")


def test_village_v7_and_v7_lite_bind_night_buildings_and_task_defaults(tmp_path: Path) -> None:
    """`experiment=village_v7` and `village_v7_lite` share the 905-class dual-world dataset across tasks."""
    v7 = _compose(["experiment=village_v7"], tmp_path, tmp_path / "run_v7")
    expected_synth = [
        tmp_path / "synthetic" / "20261213_village_v7_day",
        tmp_path / "synthetic" / "20261213_village_v7_6k",
    ]
    assert [Path(d) for d in v7.data.synthetic_dirs] == expected_synth
    assert len(v7.data.train_lists) == 4
    assert len(v7.data.val_lists) == 4
    assert any("20261213_night_pseudo_v7a" in str(p) for p in v7.data.train_lists)
    assert any("20261212_night_village_sprites" in str(p) for p in v7.data.val_lists)
    assert v7.data.night_buildings is True
    assert v7.model.num_classes == 905
    assert v7.model.net.width == 160
    assert v7.model.anneal_epochs == 0

    lite = _compose(["experiment=village_v7_lite"], tmp_path, tmp_path / "run_v7_lite")
    assert [Path(d) for d in lite.data.synthetic_dirs] == expected_synth
    assert [Path(p) for p in lite.data.train_lists] == [Path(p) for p in v7.data.train_lists]
    assert [Path(p) for p in lite.data.val_lists] == [Path(p) for p in v7.data.val_lists]
    assert lite.data.night_buildings is True
    assert lite.model.num_classes == 905
    assert lite.model.net.backbone == "mobilenetv4_conv_small.e2400_r224_in1k"

    for exp_name, expected_epochs in (("village_v7", 16), ("village_v7_lite", 12)):
        GlobalHydra.instance().clear()
        with initialize(config_path="../configs"):
            raw = compose(config_name="train.yaml", overrides=[f"experiment={exp_name}"])
        assert raw.trainer.max_epochs == expected_epochs

    for cfg_name in ("eval.yaml", "export.yaml", "predict.yaml", "pseudo_label.yaml"):
        for exp_name in ("village_v7", "village_v7_lite"):
            GlobalHydra.instance().clear()
            with initialize(config_path="../configs"):
                composed = compose(
                    config_name=cfg_name, overrides=[f"experiment={exp_name}", "ckpt_path=x.ckpt"]
                )
            assert composed.model.num_classes == 905
            assert composed.data.night_buildings is True
            assert str(composed.data.bubbles_dir).endswith("raw/art/bubbles/19.32.4") or str(
                composed.data.bubbles_dir
            ).endswith(r"raw\art\bubbles\19.32.4")


def _configure_village_test_cfg(cfg: DictConfig, coc_village_dir: Path, out_dir: Path) -> None:
    """Populate paths and lightweight test overrides for composed village eval/export configs."""
    with open_dict(cfg):
        cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
        cfg.paths.coc_data_dir = str(coc_village_dir)
        cfg.paths.output_dir = str(out_dir)
        cfg.paths.log_dir = str(out_dir)
        cfg.model.num_classes = 14
        cfg.model.net.pretrained = False
        cfg.data.image_size = [160, 288]
        cfg.data.batch_size = 4
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False


def test_screen_file_datamodule_evaluates_and_exports_without_training_files(
    tmp_path: Path, coc_village_dir: Path
) -> None:
    """`evaluate` and `export` run directly from `experiment=village_v4` without requiring synthetic or pseudo-label dirs on disk."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")

    GlobalHydra.instance().clear()
    with initialize(config_path="../configs"):
        cfg_eval = compose(
            config_name="eval.yaml",
            return_hydra_config=True,
            overrides=[
                "experiment=village_v4",
                "model.net.backbone=resnet18",
                "ckpt_path=dummy.ckpt",
            ],
        )
    _configure_village_test_cfg(cfg_eval, coc_village_dir, tmp_path / "eval")
    with open_dict(cfg_eval):
        cfg_eval.trainer.accelerator = "cpu"
        cfg_eval.trainer.devices = 1
        cfg_eval.trainer.precision = 32
        cfg_eval.logger = None

    dm = hydra.utils.instantiate(cfg_eval.data)
    model = hydra.utils.instantiate(cfg_eval.model)
    ckpt = tmp_path / "v4.ckpt"
    trainer = Trainer(accelerator="cpu", devices=1, logger=False)
    trainer.strategy.connect(model)
    trainer.save_checkpoint(ckpt)
    with open_dict(cfg_eval):
        cfg_eval.ckpt_path = str(ckpt)
    HydraConfig().set_config(cfg_eval)
    metrics, _ = evaluate(cfg_eval)
    assert "test/map50" in metrics

    GlobalHydra.instance().clear()
    with initialize(config_path="../configs"):
        cfg_export = compose(
            config_name="export.yaml",
            return_hydra_config=True,
            overrides=[
                "experiment=village_v4",
                "model.net.backbone=resnet18",
                f"ckpt_path={ckpt}",
            ],
        )
    _configure_village_test_cfg(cfg_export, coc_village_dir, tmp_path / "export")
    with open_dict(cfg_export):
        cfg_export.output_path = str(tmp_path / "export" / "v4.onnx")
    HydraConfig().set_config(cfg_export)
    exp_metrics, _ = export(cfg_export)
    assert exp_metrics["samples"] == 4
    assert dm is not None


def test_load_armies_reads_single_and_multi_army_batches(tmp_path: Path) -> None:
    """`load_armies` resolves units from `army.json` or `armies.json` and rejects missing or ambiguous matches."""
    single = tmp_path / "single"
    single.mkdir()
    (single / "army.json").write_text(
        json.dumps({
            "units": {"Archer": 2},
            "siege": "Sky Wagon",
            "heroes": ["Royal Champion"],
            "spells": {"Rage Spell": 4},
        }),
        encoding="utf-8",
    )
    f_single = single / "frame-0001.png"
    f_single.write_bytes(b"")

    multi = tmp_path / "multi"
    multi.mkdir()
    (multi / "armies.json").write_text(
        json.dumps({
            "heroes": ["Minion Prince"],
            "armies": {
                "a1": {"units": {"Valkyrie": 10}, "siege": "Battle Blimp", "spells": {"Haste": 1}}
            },
        }),
        encoding="utf-8",
    )
    f_multi = multi / "2026-12-01-pseudo2-a1-0001.png"
    f_multi.write_bytes(b"")
    assert load_armies([f_single, f_multi]) == [
        ["Archer", "Sky Wagon", "Royal Champion", "Rage Spell"],
        ["Valkyrie", "Battle Blimp", "Minion Prince", "Haste"],
    ]

    bad_name = multi / "2026-12-01-pseudo2-a2-0001.png"
    bad_name.write_bytes(b"")
    with pytest.raises(KeyError, match="Cannot match"):
        load_armies([bad_name])

    empty = tmp_path / "empty"
    empty.mkdir()
    f_empty = empty / "frame.png"
    f_empty.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=r"No army\.json"):
        load_armies([f_empty])


class _ArmyModel:
    """Stands in for a detector on a screen with a building, a card, a duplicate card and an edge card."""

    labels: ClassVar[dict[str, Any]] = {"classes": _CLASSES}

    def parameters(self):  # noqa: ANN202
        return iter([torch.zeros(1)])

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        centres = torch.tensor([[0.9, 0.85, 0.7, 0.8, 0.0]]).expand(len(images), -1)
        logits = torch.tensor([
            [
                [-5.0, 5.0],  # building
                [5.0, -5.0],  # non-edge Barbarian card
                [5.0, -5.0],  # duplicate Barbarian card beyond army count
                [5.0, -5.0],  # edge-clipped card
                [0.0, 0.0],
            ]
        ]).expand(len(images), -1, -1)
        return torch.zeros(len(images), 5, 4), centres, logits

    def _frames_of(self, decoded: tuple[torch.Tensor, ...], batch: tuple[Any, ...]) -> list[Frame]:
        boxes = torch.tensor([
            [100.0, 100, 160, 150],  # building above BAND_TOP
            [200, 743, 308, 888],  # non-edge Barbarian card
            [400, 743, 508, 888],  # duplicate Barbarian card -> ignored
            [1540, 743, 1598, 888],  # edge card (x2 >= 1592) -> ignored
        ])
        return [
            Frame(
                id=m["id"],
                size=m["size"],
                gt_boxes=torch.zeros(0, 4),
                gt_labels=torch.zeros(0, dtype=torch.long),
                boxes=boxes,
                labels=torch.tensor([1, 0, 0, 0]),
                scores=torch.tensor([0.85, 0.45, 0.4, 0.8]),
            )
            for m in batch[3]
        ]


def test_label_screens_matches_army_cards_and_omits_card_row_ignore(tmp_path: Path) -> None:
    """With `armies`, one matching non-edge card per expected unit becomes `battle`, extras stay `ignore`, and card-row `ignore_regions` are dropped."""
    path = tmp_path / "scout.png"
    Image.new("RGB", (1600, 900)).save(path)
    (screen,) = label_screens(
        _ArmyModel(),  # ty: ignore[invalid-argument-type]
        [path],
        (36, 64),
        keep_score=0.7,
        ignore_score=0.3,
        ignore_regions=[[0, 0, 100, 100], [0, 728, 1600, 900]],
        armies=[["Barbarian"]],
    )
    assert [(b["unit"], b["style"]) for b in screen["boxes"]] == [
        ("Cannon_3", "3x3"),
        ("Barbarian", "battle"),
        (None, "ignore"),
        (None, "ignore"),
        (None, "ignore"),
    ]
    assert screen["boxes"][1]["score"] == pytest.approx(0.85)
    assert screen["boxes"][-1]["box"] == [0.0, 0.0, 100.0, 100.0]
    with pytest.raises(KeyError, match="UnknownUnit"):
        label_screens(
            _ArmyModel(),  # ty: ignore[invalid-argument-type]
            [path],
            (36, 64),
            keep_score=0.7,
            ignore_score=0.3,
            ignore_regions=[],
            armies=[["UnknownUnit"]],
        )


def test_screen_file_datamodule_test_fallback_and_predict_without_exams(
    tmp_path: Path, coc_village_dir: Path
) -> None:
    """Standalone test stage falls back to `val_lists`, errors clearly when absent, and `predict_dir` still runs."""
    val_root = tmp_path / "val_data"
    lbl_dir = _write_labels(
        val_root,
        "s1",
        (64, 36),
        [
            {
                "file": "v.png",
                "screen": "village",
                "world": "day",
                "boxes": [{"box": [10, 5, 30, 20], "unit": "Cannon_3", "style": "3x3"}],
            }
        ],
        val=[0],
    )
    dm = ScreenFileDataModule(
        icons_dir=str(coc_village_dir / "raw" / "art" / "icons" / "19.32.4"),
        buildings_dir=str(coc_village_dir / "raw" / "art" / "buildings" / "19.32.4"),
        data_root=str(val_root),
        synthetic_dirs=[],
        val_lists=[str(lbl_dir / "val.txt")],
        image_size=(36, 64),
        batch_size=1,
        num_workers=0,
    )
    dm.setup("test")
    assert len(dm.test_dataloader()) == 1

    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    Image.new("RGB", (64, 36)).save(pred_dir / "p.png")
    dm_empty = ScreenFileDataModule(
        icons_dir=str(coc_village_dir / "raw" / "art" / "icons" / "19.32.4"),
        buildings_dir=str(coc_village_dir / "raw" / "art" / "buildings" / "19.32.4"),
        data_root=str(val_root),
        synthetic_dirs=[],
        val_lists=[str(tmp_path / "missing_val.txt")],
        predict_dir=str(pred_dir),
        image_size=(36, 64),
        batch_size=1,
        num_workers=0,
    )
    with pytest.raises(RuntimeError, match="No exam datasets or validation split files"):
        dm_empty.setup("test")
    dm_empty.setup("predict")
    assert len(dm_empty.predict_dataloader()) == 1


def test_compact_screen_files_and_val_dataloader_workers(
    tmp_path: Path, coc_village_dir: Path
) -> None:
    """`ScreenFiles` compact storage preserves exact items and `val_dataloader` uses zero workers."""
    val_root = tmp_path / "val_data"
    lbl_dir = _write_labels(
        val_root,
        "s1",
        (64, 36),
        [
            {
                "file": "v.png",
                "screen": "village",
                "world": "day",
                "boxes": [{"box": [10, 5, 30, 20], "unit": "Cannon_3", "style": "3x3"}],
            }
        ],
        val=[0],
    )
    train_ds = ScreenFiles(
        lbl_dir / "labels.json", val_root, _CLASSES, (36, 64), augment=True, gpu_augment=True
    )
    assert len(train_ds) == 1
    assert train_ds._styles is None
    assert train_ds.items[0]["screen"] == "village"
    tensor_a = train_ds[0][0]
    tensor_b = train_ds[0][0]
    # GPU augment mode skips CPU degrade/jitter, so unzoomed reads return clean pixels deterministically.
    assert torch.equal(tensor_a, tensor_b)

    cpu_ds = ScreenFiles(
        lbl_dir / "labels.json", val_root, _CLASSES, (36, 64), augment=True, gpu_augment=False
    )
    assert cpu_ds[0][0].shape == (3, 36, 64)

    synth_dir = _write_set(
        val_root / "synth",
        (64, 36),
        [{"file": "a.jpg", "screen": "battle", "world": "day", "boxes": []}],
    )
    dm = ScreenFileDataModule(
        icons_dir=str(coc_village_dir / "raw" / "art" / "icons" / "19.32.4"),
        buildings_dir=str(coc_village_dir / "raw" / "art" / "buildings" / "19.32.4"),
        data_root=str(val_root),
        synthetic_dirs=[str(synth_dir)],
        val_lists=[str(lbl_dir / "val.txt")],
        image_size=(36, 64),
        batch_size=1,
        num_workers=2,
    )
    assert dm.gpu_augment is True
    assert dm.num_workers == 2
    dm.setup("validate")
    assert dm.train_dataloader().num_workers == 2
    assert dm.val_dataloader().num_workers == 0


def test_screen_files_set_augment_and_bubble_pseudolabels(tmp_path: Path) -> None:
    """`set_augment(False)` disables jitter/degrade via shared memory, and `label_screens` keeps confident bubbles."""
    classes = [
        {"index": 0, "key": "day/Archer", "en": "Archer", "world": "day"},
        {
            "index": 1,
            "key": "day/Cannon_3",
            "name": "Cannon",
            "en": "Cannon",
            "world": "day",
            "kind": "building",
            "levels": [3, 3],
            "footprint": [3, 3],
        },
        {
            "index": 2,
            "key": "day/bubble/day_gold",
            "name": "Gold",
            "en": "Gold",
            "world": "day",
            "kind": "bubble",
            "class_id": "bubble_day_gold",
            "full": False,
        },
    ]
    folder = _write_labels(
        tmp_path,
        "bub",
        (64, 36),
        [{"file": "0.png", "screen": "village", "world": "day", "boxes": []}],
    )
    ds = ScreenFiles(folder / "labels.json", tmp_path, classes, (36, 64), augment=True)
    assert bool(ds._augment_enabled.item()) is True
    img = torch.full((3, 36, 64), 0.5)
    ds[0]
    ds.set_augment(False)
    assert bool(ds._augment_enabled.item()) is False
    tensor_clean = ds[0][0]
    assert torch.equal(tensor_clean, ds[0][0])
    assert img.shape == tensor_clean.shape

    class _BubbleModel:
        labels: ClassVar[dict[str, Any]] = {"classes": classes}

        def parameters(self):  # noqa: ANN202
            return iter([torch.zeros(1)])

        def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
            centres = torch.tensor([[0.9, 0.9]]).expand(len(images), -1)
            return torch.zeros(len(images), 2, 4), centres, torch.zeros(len(images), 2, 3)

        def _frames_of(
            self, decoded: tuple[torch.Tensor, ...], batch: tuple[Any, ...]
        ) -> list[Frame]:
            return [
                Frame(
                    id=m["id"],
                    size=m["size"],
                    gt_boxes=torch.zeros(0, 4),
                    gt_labels=torch.zeros(0, dtype=torch.long),
                    boxes=torch.tensor([
                        [100.0, 100.0, 156.0, 166.0],
                        [100.0, 740.0, 156.0, 800.0],
                    ]),
                    labels=torch.tensor([2, 2]),
                    scores=torch.tensor([0.85, 0.85]),
                )
                for m in batch[3]
            ]

    scout = tmp_path / "raw" / "screens" / "bub" / "0.png"
    (screen,) = label_screens(
        _BubbleModel(),  # ty: ignore[invalid-argument-type]
        [scout],
        (36, 64),
        keep_score=0.7,
        ignore_score=0.3,
        ignore_regions=[],
        armies=[["Archer"]],
    )
    assert [(b["unit"], b["style"]) for b in screen["boxes"]] == [
        ("bubble_day_gold", "bubble"),
        (None, "ignore"),
    ]
