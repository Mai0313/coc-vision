import json
import hashlib
from pathlib import Path

from PIL import Image
import pytest
from scripts import prepare_night_split
from scripts.prepare_night_split import prepare

from coc_vision.data.unit_icon_datamodule import UnitIconDataModule
from coc_vision.data.components.eval_guard import exam_screens
from coc_vision.data.components.screen_files import ScreenFiles
from coc_vision.data.components.field_datasets import FieldDataset


@pytest.fixture
def openings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    monkeypatch.setattr(
        prepare_night_split,
        "_EXPECTED",
        {(s, i): 1 for s in ("train", "val", "test") for i in ("1", "2")},
    )
    folder = tmp_path / "raw/screens/mixed"
    folder.mkdir(parents=True)
    paths = []
    records = ["file\tstage\tsha256"]
    for run in ("2026-12-08-043028", "2026-12-08-114336", "2026-12-07-002935"):
        for stage in (1, 2):
            path = folder / f"{run}-attack-run-{stage:04}.png"
            Image.new("RGB", (16, 9), (len(paths), 0, 0)).save(path)
            paths.append(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            records.append(f"{path.relative_to(tmp_path).as_posix()}\t{stage}\t{digest}")
    (folder / "worlds.tsv").write_text(
        "".join(f"{p.stem}\tnight\n" for p in paths), encoding="utf-8"
    )
    source = tmp_path / "raw/night/20261212/openings.tsv"
    source.parent.mkdir(parents=True)
    source.write_text("\n".join(records), encoding="utf-8")
    return paths


def test_keep_both_stages_of_each_run_together(tmp_path: Path, openings: list[Path]) -> None:
    assert prepare(tmp_path) == {(s, i): 1 for s in ("train", "val", "test") for i in ("1", "2")}
    labels = tmp_path / "labels/20261212_night_split"
    for split, paths in (("train", openings[:2]), ("val", openings[2:4])):
        names = (labels / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        assert [tmp_path / name for name in names] == paths
    assert exam_screens(openings, tmp_path / "eval") == openings[4:]
    frames = tmp_path / "eval/night/frames"
    assert (frames / "worlds.tsv").read_text(encoding="utf-8").splitlines() == [
        f"{p.stem}\tnight" for p in openings[4:]
    ]
    for p in openings[4:]:
        assert (frames / p.name).read_bytes() == p.read_bytes()
    with pytest.raises(FileExistsError):
        prepare(tmp_path)


@pytest.mark.parametrize("fault", ["changed", "duplicate", "missing_stage", "day", "unknown_run"])
def test_invalid_snapshot_writes_nothing(tmp_path: Path, openings: list[Path], fault: str) -> None:
    source = tmp_path / "raw/night/20261212/openings.tsv"
    rows = source.read_text(encoding="utf-8").splitlines()
    if fault == "changed":
        openings[-1].write_bytes(b"changed")
    elif fault == "duplicate":
        rows.append(rows[1])
    elif fault == "missing_stage":
        rows.pop()
    elif fault == "day":
        (openings[-1].parent / "worlds.tsv").write_text("", encoding="utf-8")
    else:
        old = openings[-1]
        new = old.rename(old.with_name(old.name.replace("2026-", "2027-")))
        worlds = new.parent / "worlds.tsv"
        worlds.write_text(
            worlds.read_text(encoding="utf-8").replace(old.stem, new.stem), encoding="utf-8"
        )
        rows[-1] = rows[-1].replace(old.name, new.name)
    source.write_text("\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Changed|Unknown|Unexpected counts"):
        prepare(tmp_path)
    assert not (tmp_path / "eval").exists()
    assert not (tmp_path / "labels").exists()


def test_existing_exam_with_a_different_name(tmp_path: Path, openings: list[Path]) -> None:
    exam = tmp_path / "eval/battle_cards/frames/earlier.png"
    exam.parent.mkdir(parents=True)
    exam.write_bytes(openings[0].read_bytes())
    with pytest.raises(ValueError, match="already reserved"):
        prepare(tmp_path)
    assert not (tmp_path / "labels").exists()


def test_incomplete_snapshot_with_both_stages(
    tmp_path: Path, openings: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(prepare_night_split._EXPECTED, ("train", "1"), 2)
    with pytest.raises(ValueError, match="Unexpected counts"):
        prepare(tmp_path)


@pytest.mark.parametrize("alias", ["original", "case", "copy"])
def test_originals_are_reserved_even_outside_eval(
    tmp_path: Path, openings: list[Path], coc_data_dir: Path, alias: str
) -> None:
    prepare(tmp_path)
    exams = tmp_path / "eval"
    raw = openings[-1]
    if alias != "original":
        name = raw.name.upper() if alias == "case" else "copy.png"
        raw = raw.rename(raw.with_name(name))
    metadata = tmp_path / "labels.json"
    screen = {"file": raw.name, "screen": "village", "world": "night", "boxes": []}
    metadata.write_text(json.dumps({"screens": [screen]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Reserved"):
        ScreenFiles(metadata, raw.parent, [], (9, 16), eval_dir=exams)
    record = {"id": "sample", "image": raw.relative_to(tmp_path).as_posix()}
    metadata.write_text(json.dumps({"records": [record]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Reserved"):
        FieldDataset(metadata, eval_dir=exams)
    data = UnitIconDataModule(
        icons_dir=str(coc_data_dir / "raw/art/icons/19.32.4"),
        backgrounds_dir=str(raw.parent),
        eval_dir=str(exams),
    )
    with pytest.raises(ValueError, match="Reserved"):
        data.synthetic(1, seed=0)
