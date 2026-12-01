import json
from typing import Any, cast
from pathlib import Path

from PIL import Image
import hydra
from hydra import compose, initialize
import pytest
from omegaconf import OmegaConf, DictConfig

from coc_vision.synthesize import synthesize


def _compose(root: Path, out: Path, **overrides: object) -> tuple[DictConfig, dict[str, Any]]:
    with initialize(config_path="../configs", version_base="1.3"):
        cfg = compose(
            config_name="synthesize.yaml",
            overrides=[
                f"paths.coc_data_dir={root.as_posix()}",
                "paths.root_dir=.",
                f"out_dir={out.as_posix()}",
                "name=test",
                *(f"{k}={v}" for k, v in overrides.items()),
            ],
        )
    return cfg, cast("dict[str, Any]", OmegaConf.to_container(cfg.data, resolve=True))


def _run(root: Path, out: Path, count: int, seed: int = 1) -> dict[str, Any]:
    cfg, settings = _compose(root, out, count=count, seed=seed)
    data = hydra.utils.instantiate(cfg.data)
    return synthesize(
        data, out, count, seed, workers=1, quality=92, settings=settings, coc_data_dir=root
    )


def test_a_set_holds_screens_at_the_input_size_with_every_box_named(
    coc_village_dir: Path, tmp_path: Path
) -> None:
    """Every screen is a JPEG at the network's size, listed in labels.json with boxes inside it, each naming a class of the set or none; set.json keeps the seed and the settings with paths relative to the data folder."""
    out = tmp_path / "set"
    record = _run(coc_village_dir, out, count=4)
    listing = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert [s["file"] for s in listing["screens"]] == [f"{i:06d}.jpg" for i in range(4)]
    keys = set(record["classes"])
    boxes = 0
    for s in listing["screens"]:
        with Image.open(out / "frames" / s["file"]) as im:
            assert (im.format, im.size) == ("JPEG", (1024, 576))
        assert s["world"] in {"day", "night"}
        assert s["screen"] in {"battle", "menu"}
        for b in s["boxes"]:
            x1, y1, x2, y2 = b["box"]
            assert 0 <= x1 < x2 <= 1024
            assert 0 <= y1 < y2 <= 576
            assert b["key"] is None or b["key"] in keys
            boxes += 1
    assert boxes
    saved = json.loads((out / "set.json").read_text(encoding="utf-8"))
    assert saved["seed"] == 1
    assert saved["data"]["icons_dir"] == "raw/art/icons/19.32.4"
    assert not (out / "progress.jsonl").exists()


def test_a_set_resumes_and_draws_each_screen_from_its_seed_alone(
    coc_village_dir: Path, tmp_path: Path
) -> None:
    """A larger count draws only the missing screens, a deleted screen is drawn again the same, and other settings are refused."""
    out = tmp_path / "set"
    _run(coc_village_dir, out, count=2)
    first = (out / "frames" / "000001.jpg").read_bytes()
    (out / "frames" / "000001.jpg").unlink()
    # A run killed mid-write leaves half a line behind.
    (out / "progress.jsonl").write_text('{"index": 1, "file": "0000', encoding="utf-8")
    _run(coc_village_dir, out, count=3)
    assert (out / "frames" / "000001.jpg").read_bytes() == first
    listing = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    assert len(listing["screens"]) == 3
    with pytest.raises(ValueError, match="seed"):
        _run(coc_village_dir, out, count=3, seed=2)
