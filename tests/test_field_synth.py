"""Tests for synthetic field rendering, synthesize_field, and prepare_field_labels."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from PIL import Image
import numpy as np
import pytest
from omegaconf import OmegaConf
from scripts.prepare_night_ground import prepare as prepare_night_ground

from coc_vision.synthesize_field import synthesize_field, _collect_hud_frames
from coc_vision.prepare_field_labels import prepare_field_labels
from coc_vision.data.components.field_synth import FieldRenderer, FieldSynthConfig
from coc_vision.data.components.village_synth import VillageRenderer, load_buildings
from coc_vision.models.components.field_geometry import (
    MASK_NEG,
    MASK_POS,
    MASK_IGNORE,
    FIELD_CHANNELS,
    HUD_BUTTON_BOXES,
    FieldLattice,
    decode_field_mask,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_fake_buildings_dir(root: Path) -> Path:
    """Create a minimal synthetic buildings asset directory in ``tmp_path``."""
    bdir = root / "buildings"
    bdir.mkdir(parents=True, exist_ok=True)

    # 120x90 RGBA sprites and a 600x400 ground texture.
    b_img = Image.new("RGBA", (120, 90), (180, 120, 60, 255))
    b_img.save(bdir / "cannon.png")

    w_img = Image.new("RGBA", (60, 60), (90, 90, 100, 255))
    w_img.save(bdir / "wall_post.png")

    obs_img = Image.new("RGBA", (80, 80), (40, 120, 40, 255))
    obs_img.save(bdir / "tree.png")

    g_img = Image.new("RGBA", (800, 500), (80, 140, 60, 255))
    g_img.save(bdir / "ground.png")

    manifest = {
        "tile_units": 30.0,
        "images": [
            {
                "world": "day",
                "kind": "ground",
                "name": "classic",
                "file": "ground.png",
                "anchor": [400, 250],
            },
            {
                "world": "day",
                "kind": "building",
                "class_id": "cannon_1",
                "name": "Cannon",
                "en": "Cannon",
                "zh": None,
                "levels": [1, 1],
                "footprint": [3, 3],
                "data_id": 1,
                "file": "cannon.png",
                "anchor": [60, 45],
            },
            {
                "world": "day",
                "kind": "wall",
                "name": "Wall",
                "levels": [1, 1],
                "variant": "post",
                "file": "wall_post.png",
                "anchor": [30, 30],
            },
            {
                "world": "day",
                "kind": "obstacle",
                "name": "Tree",
                "footprint": [2, 2],
                "file": "tree.png",
                "anchor": [40, 40],
            },
            {
                "world": "day",
                "kind": "obstacle",
                "name": "TombStone",
                "footprint": [1, 1],
                "file": "tree.png",
                "anchor": [40, 40],
            },
        ],
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bdir


def test_field_renderer_masks_and_hud(tmp_path: Path) -> None:
    """Verify playable, no_deploy, wall masks and HUD zeroing on synthetic frames."""
    bdir = _write_fake_buildings_dir(tmp_path)
    classes = load_buildings(bdir)
    village = VillageRenderer(bdir, classes)

    hud = np.zeros((900, 1600, 4), dtype=np.uint8)
    hud[20:100, 20:200] = (20, 20, 20, 255)

    cfg = FieldSynthConfig(p_hud=1.0, p_zone=1.0)
    fake_card = Image.new("RGBA", (112, 153), (220, 180, 70, 255))
    renderer = FieldRenderer(village=village, config=cfg, hud=hud, battle_cards=[fake_card])
    sample = renderer.render(np.random.default_rng(42))

    assert sample.image.size == (1600, 900)
    assert sample.mask.shape == (288, 512, 3)
    assert sample.mask.dtype == np.uint8
    assert sample.has_red_line is True

    targets, valid = decode_field_mask(sample.mask)
    assert np.all(valid == 1.0)

    # Playable channel must match the pure geometric diamond (unmasked by HUD).
    expected_playable = sample.lattice.render_diamond_mask((288, 512)).astype(np.float32)
    np.testing.assert_array_equal(targets[0], expected_playable)

    # Bottom HUD band (y >= 727 -> row >= 233 in 288px height) must zero no_deploy and wall.
    hud_row = int(np.ceil(727 * 288 / 900))
    assert np.all(targets[1, hud_row:, :] == 0.0)
    assert np.all(targets[2, hud_row:, :] == 0.0)


def test_obstacles_excluded_from_no_deploy_and_wall(tmp_path: Path) -> None:
    """Verify obstacles and decorations never mark no_deploy or wall masks."""
    bdir = _write_fake_buildings_dir(tmp_path)
    # Remove buildings and walls from manifest so only ground + obstacles remain.
    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    manifest["images"] = [
        p for p in manifest["images"] if p["kind"] in ("ground", "obstacle", "decoration")
    ]
    (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    village = VillageRenderer(bdir, [])
    # Force compartment layout so place_packed places tombstones with zero walls/buildings.
    renderer = FieldRenderer(
        village=village, config=FieldSynthConfig(p_compartment=1.0, p_hud=0.0, p_zone=0.0)
    )
    sample = renderer.render(np.random.default_rng(7))
    assert np.all(sample.mask[..., 1] == MASK_NEG)
    assert np.all(sample.mask[..., 2] == MASK_NEG)


def test_collect_hud_frames_excludes_eval_and_night_tsv(tmp_path: Path) -> None:
    """Verify _collect_hud_frames skips eval basename/SHA-256 collisions and night frames."""
    eval_dir = tmp_path / "eval" / "villages" / "frames"
    eval_dir.mkdir(parents=True)
    ev_img = eval_dir / "eval_frame.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(ev_img)

    hud_dir = tmp_path / "raw" / "screens" / "20261201_scout_farming"
    hud_dir.mkdir(parents=True)
    dup_name = hud_dir / "eval_frame.png"
    dup_hash = hud_dir / "copied_eval.png"
    night_img = hud_dir / "bb_frame.png"
    day_img = hud_dir / "good_day.png"
    Image.new("RGB", (64, 64), (99, 99, 99)).save(dup_name)
    dup_hash.write_bytes(ev_img.read_bytes())
    Image.new("RGB", (64, 64), (30, 40, 50)).save(night_img)
    Image.new("RGB", (64, 64), (50, 60, 70)).save(day_img)
    (hud_dir / "worlds.tsv").write_text("bb_frame\tnight\ngood_day\tday\n", encoding="utf-8")

    found = _collect_hud_frames([hud_dir], eval_dir=tmp_path / "eval")
    assert found == [day_img]


def test_synthesize_field_end_to_end_and_resume(tmp_path: Path) -> None:
    """Verify synthesize_field writes expected artifacts and resumes cleanly."""
    bdir = _write_fake_buildings_dir(tmp_path)
    hud_dir = tmp_path / "hud_frames"
    hud_dir.mkdir()
    for i in range(2):
        Image.new("RGB", (1600, 900), (50 + i * 20, 60, 70)).save(hud_dir / f"h_{i}.png")

    out_dir = tmp_path / "out_synth"
    cfg = OmegaConf.create({
        "out_dir": str(out_dir),
        "count": 3,
        "seed": 11,
        "workers": 1,
        "quality": 90,
        "image_size": [144, 256],
        "mask_size": [72, 128],
        "preview_count": 3,
        "buildings_dir": str(bdir),
        "bubbles_dir": None,
        "editor_ground": None,
        "eval_dir": str(tmp_path / "eval"),
        "hud_dirs": [str(hud_dir)],
    })
    synthesize_field(cfg)

    labels = json.loads((out_dir / "labels.json").read_text(encoding="utf-8"))
    assert labels["version"] == 1
    assert labels["channels"] == list(FIELD_CHANNELS)
    assert len(labels["records"]) == 3
    assert (out_dir / "set.json").is_file()
    assert (out_dir / "hud.png").is_file()
    assert (out_dir / "preview.png").is_file()
    assert (out_dir / "frames" / "000000.jpg").is_file()
    assert (out_dir / "masks" / "000000.png").is_file()

    # Resume with larger count using spawn multiprocessing (workers=2).
    cfg.count = 5
    cfg.workers = 2
    synthesize_field(cfg)
    labels2 = json.loads((out_dir / "labels.json").read_text(encoding="utf-8"))
    assert len(labels2["records"]) == 5


def test_night_measurements_must_match_frozen_split(tmp_path: Path) -> None:
    """Inferred edges and hidden regions carry no loss."""
    source = tmp_path / "raw/night/20261212_geometry"
    split = tmp_path / "labels/20261212_night_split"
    source.mkdir(parents=True)
    split.mkdir(parents=True)
    tiles = {
        k: {"buildings": [[25, 25]], "walls": [[24, 25]]} for k in ("a.png", "b.png", "c.png")
    }
    (source / "tiles.json").write_text(json.dumps(tiles), encoding="utf-8")
    header = "file,stage,scene,cx,cy,pitch,u_basis,v_basis\n"
    (source / "camera.csv").write_text(
        header + "a.png,1,grass,800,450,32,pair,pair\nb.png,2,cave,1150,450,44,ul,ll\n",
        encoding="utf-8",
    )
    (source / "val_camera.csv").write_text(
        header + "c.png,2,cave,820,430,31,pair,pair\n", encoding="utf-8"
    )
    (split / "train.txt").write_text("a.png\nb.png\n", encoding="utf-8")
    (split / "val.txt").write_text("a.png\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frozen val"):
        prepare_night_ground(tmp_path)
    (split / "val.txt").write_text("c.png\n", encoding="utf-8")
    prepare_night_ground(tmp_path)
    dest = tmp_path / "labels/20261212_night_field_sprites"
    assert (dest / "train.txt").read_text(encoding="utf-8") == "a\nb\n"
    assert (dest / "val.txt").read_text(encoding="utf-8") == "c\n"
    with Image.open(dest / "masks/a.png") as image:
        mask = np.asarray(image)
    assert np.all(mask[-1, :, 1:] == MASK_IGNORE)
    assert (mask[..., 1] == MASK_POS).sum() > (mask[..., 2] == MASK_POS).sum() > 0
    with Image.open(dest / "masks/b.png") as im:
        assert np.all(np.asarray(im)[..., 0] == MASK_IGNORE)
    assert mask[144, 256, 0] == MASK_POS
    assert mask[144, 450, 0] == MASK_NEG


def test_night_field_masks_and_world_isolation(tmp_path: Path) -> None:
    """Night scenes use the 34-tile inner ground and cannot resume a day dataset."""
    folder = _write_fake_buildings_dir(tmp_path)
    manifest = folder / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for pic in data["images"]:
        pic["world"] = "night"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    village = VillageRenderer(folder, [])
    for packed in (0.0, 1.0):
        village.config.p_packed = packed
        for seed in range(5):
            buildings, walls, _ = village.night_layout(np.random.default_rng(seed), 1.0)
            assert walls
            assert all(8 <= x <= 42 - b.n for b in buildings + walls for x in (b.i0, b.j0))
    cfg = FieldSynthConfig(world="night", p_hud=0, p_zone=0)
    sample = FieldRenderer(village=village, config=cfg).render(np.random.default_rng(19))
    ground, zone, wall = sample.mask.transpose(2, 0, 1) == MASK_POS
    np.testing.assert_array_equal(
        ground, sample.lattice.render_diamond_mask(cfg.mask_size, lo=8, hi=42)
    )
    assert wall.any()
    assert not (wall & ~ground).any()
    assert zone.sum() > wall.sum()
    assert not (wall & ~zone).any()
    assert not sample.has_red_line

    dest = tmp_path / "night"
    task = OmegaConf.create({
        "world": "night",
        "out_dir": str(dest),
        "buildings_dir": str(folder),
        "eval_dir": str(tmp_path / "eval"),
        "image_size": [144, 256],
        "mask_size": [72, 128],
        "count": 1,
        "workers": 1,
        "quality": 90,
        "seed": 34,
        "preview_count": 0,
    })
    synthesize_field(task)
    saved = json.loads((dest / "labels.json").read_text(encoding="utf-8"))
    assert saved["channels"] == ["inner_ground", "no_deploy", "wall"]
    assert saved["records"][0]["lattice"] is None
    task.world = "day"
    with pytest.raises(ValueError, match="other world"):
        synthesize_field(task)

    for pic in data["images"]:
        if pic["kind"] == "ground":
            pic["world"] = "day"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    task.world = "night"
    task.out_dir = str(tmp_path / "no_ground")
    with pytest.raises(ValueError, match="night ground"):
        synthesize_field(task)


def _lattice_entry(path: Path, outcome: str, anchor: str = "red_line") -> dict[str, Any]:
    lat = FieldLattice.from_center(800.0, 440.0, 20.0)
    if outcome != "fitted":
        return {"path": str(path), "outcome": outcome, "fit": None}
    return {
        "path": str(path),
        "outcome": "fitted",
        "fit": {
            "found": {
                "period": lat.period,
                "u0": lat.u0,
                "v0": lat.v0,
                "anchor_i": anchor,
                "anchor_j": anchor,
            }
        },
    }


def _setup_fake_coc_data(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a synthetic coc_data_dir with eval and train/val frames."""
    coc = tmp_path / "coc"
    eval_v = coc / "eval" / "villages" / "frames"
    eval_v.mkdir(parents=True)
    raw_s = coc / "raw" / "screens"
    lat_dir = coc / "raw" / "lattice"
    lat_dir.mkdir(parents=True)

    e_red = eval_v / "ev_red.png"
    e_open = eval_v / "ev_open.png"
    e_lawn = eval_v / "ev_lawn.png"
    e_night = eval_v / "ev_night.png"
    for p, rgb in (
        (e_red, (10, 20, 30)),
        (e_open, (40, 50, 60)),
        (e_lawn, (70, 80, 90)),
        (e_night, (100, 110, 120)),
    ):
        Image.new("RGB", (160, 90), rgb).save(p)

    eval_json = lat_dir / "20261207_eval_existing.json"
    eval_json.write_text(
        json.dumps({
            "outcome": "read",
            "frames": [
                _lattice_entry(e_red, "fitted", "red_line"),
                _lattice_entry(e_open, "open_period"),
                _lattice_entry(e_lawn, "fitted", "lawn_edge"),
                _lattice_entry(e_night, "night"),
            ],
        }),
        encoding="utf-8",
    )

    for sub in (
        "20261129_scout_tests",
        "20261205_attack_farming",
        "20261206_attack_farming",
        "20261201_scout_farming",
    ):
        (raw_s / sub).mkdir(parents=True)

    f_test = raw_s / "20261129_scout_tests" / "st1.png"
    f_dup_name = raw_s / "20261205_attack_farming" / "ev_red.png"
    f_dup_hash = raw_s / "20261205_attack_farming" / "renamed_copy.png"
    f_train = raw_s / "20261205_attack_farming" / "atk_train.png"
    f_val_atk = raw_s / "20261206_attack_farming" / "atk_val.png"
    f_shared_a = raw_s / "20261205_attack_farming" / "shared_stem.png"
    f_shared_b = raw_s / "20261206_attack_farming" / "shared_stem.png"

    for p, rgb in (
        (f_test, (1, 2, 3)),
        (f_dup_name, (4, 5, 6)),
        (f_train, (7, 8, 9)),
        (f_val_atk, (10, 11, 12)),
        (f_shared_a, (13, 14, 15)),
        (f_shared_b, (16, 17, 18)),
    ):
        Image.new("RGB", (160, 90), rgb).save(p)
    f_dup_hash.write_bytes(e_open.read_bytes())

    train_entries = [
        _lattice_entry(p, "fitted", "red_line")
        for p in (f_test, f_dup_name, f_dup_hash, f_train, f_val_atk, f_shared_a, f_shared_b)
    ]
    for i in range(6):
        sp = raw_s / "20261201_scout_farming" / f"scout_{i:02d}.png"
        Image.new("RGB", (160, 90), (20 + i, 30, 40)).save(sp)
        train_entries.append(_lattice_entry(sp, "fitted", "red_line"))

    train_json = lat_dir / "20261205_lattice_all.json"
    train_json.write_text(
        json.dumps({"outcome": "read", "frames": train_entries}), encoding="utf-8"
    )
    return coc, eval_json, train_json


def test_prepare_field_labels_eval_and_leak_guard(tmp_path: Path) -> None:
    """Verify prepare_field_labels builds eval/field and excludes eval/scout_tests from train."""
    coc, eval_json, train_json = _setup_fake_coc_data(tmp_path)

    cfg = OmegaConf.create({
        "paths": {"coc_data_dir": str(coc)},
        "mask_size": [72, 128],
        "val_scout_count": 3,
        "eval_json": str(eval_json),
        "eval_out_dir": str(coc / "eval" / "field"),
        "train_jsons": [str(train_json)],
        "train_out_dir": str(coc / "labels" / "20261207_field_lattice_v1"),
    })
    stats = prepare_field_labels(cfg)
    assert stats["eval"] == {"total": 2, "hard": 1}

    eval_out = coc / "eval" / "field"
    assert (eval_out / "hard_ids.txt").read_text(encoding="utf-8").strip() == "villages__ev_open"
    open_mask = np.asarray(Image.open(eval_out / "masks" / "villages__ev_open.png"))
    assert np.all(open_mask == MASK_IGNORE)
    red_mask = np.asarray(Image.open(eval_out / "masks" / "villages__ev_red.png"))
    assert np.all(red_mask[..., 1] == MASK_IGNORE)
    assert np.all(red_mask[..., 2] == MASK_IGNORE)
    assert set(np.unique(red_mask[..., 0]).tolist()).issubset({MASK_NEG, MASK_POS})

    train_out = coc / "labels" / "20261207_field_lattice_v1"
    train_ids = (train_out / "train.txt").read_text(encoding="utf-8").splitlines()
    val_ids = (train_out / "val.txt").read_text(encoding="utf-8").splitlines()
    all_ids = set(train_ids) | set(val_ids)
    assert "20261129_scout_tests__st1" not in all_ids
    assert "20261205_attack_farming__ev_red" not in all_ids
    assert "20261205_attack_farming__renamed_copy" not in all_ids
    assert "20261205_attack_farming__atk_train" in train_ids
    assert "20261205_attack_farming__shared_stem" in train_ids
    assert "20261206_attack_farming__atk_val" in val_ids
    assert "20261206_attack_farming__shared_stem" in val_ids
    assert len(val_ids) == 5  # 2 attack_farming + 3 stratified scout
    assert len(train_ids) == 5  # 2 attack_farming + 3 remaining scout


def test_conditional_hud_buttons_drop_and_keep(tmp_path: Path) -> None:
    """Verify _apply_hud randomly drops optional buttons without zeroing dropped boxes."""
    bdir = _write_fake_buildings_dir(tmp_path)
    village = VillageRenderer(bdir, load_buildings(bdir))

    hud = np.zeros((900, 1600, 4), dtype=np.uint8)
    for box in HUD_BUTTON_BOXES.values():
        x0, y0, x1, y1 = box
        hud[y0:y1, x0:x1] = (200, 50, 220, 255)

    renderer = FieldRenderer(village=village, config=FieldSynthConfig(p_hud=1.0), hud=hud)
    base = Image.new("RGB", (1600, 900), (80, 140, 60))

    hero_kept = 0
    hero_dropped = 0
    for seed in range(25):
        out_img, hud_opaque = renderer._apply_hud(base.copy(), np.random.default_rng(seed))
        out_arr = np.asarray(out_img)
        # end_battle has p=1.0 so it must always be opaque and drawn.
        assert hud_opaque[670, 100]
        assert tuple(out_arr[670, 100].tolist()) == (200, 50, 220)
        if hud_opaque[670, 620]:
            hero_kept += 1
            assert tuple(out_arr[670, 620].tolist()) == (200, 50, 220)
        else:
            hero_dropped += 1
            assert tuple(out_arr[670, 620].tolist()) == (80, 140, 60)

    assert hero_kept > 0
    assert hero_dropped > 0


def test_partial_hud_does_not_zero_absent_button_boxes(tmp_path: Path) -> None:
    """Verify _apply_hud only masks HUD buttons that actually have opaque pixels in hud."""
    bdir = _write_fake_buildings_dir(tmp_path)
    village = VillageRenderer(bdir, load_buildings(bdir))

    hud = np.zeros((900, 1600, 4), dtype=np.uint8)
    x0, y0, x1, y1 = HUD_BUTTON_BOXES["end_battle"]
    hud[y0:y1, x0:x1] = (200, 50, 220, 255)

    renderer = FieldRenderer(village=village, config=FieldSynthConfig(p_hud=1.0), hud=hud)
    base = Image.new("RGB", (1600, 900), (80, 140, 60))

    for seed in range(10):
        _, hud_opaque = renderer._apply_hud(base.copy(), np.random.default_rng(seed))
        assert hud_opaque[670, 100]
        assert not hud_opaque[670, 350]
        assert not hud_opaque[670, 620]
        assert not hud_opaque[640, 1450]
