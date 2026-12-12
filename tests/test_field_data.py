from __future__ import annotations

import json
from typing import Any
from pathlib import Path

from PIL import Image
from hydra import compose, initialize_config_dir
import numpy as np
import torch
import pytest
from omegaconf import OmegaConf, ListConfig
from hydra.utils import instantiate

from coc_vision.pseudo_label_field import (
    _extract_lattice,
    _postprocess_masks,
    _load_lattice_index,
    _collect_screen_paths,
    _apply_geometric_clamp,
    run_pseudo_label_field,
)
from coc_vision.models.field_module import FieldLitModule
from coc_vision.data.field_datamodule import FieldDataModule
from coc_vision.models.components.field_net import FieldNet
from coc_vision.data.components.field_datasets import FieldDataset
from coc_vision.models.components.field_geometry import (
    MASK_NEG,
    MASK_POS,
    SCREEN_H,
    SCREEN_W,
    MASK_IGNORE,
    FIELD_CHANNELS,
    HUD_BUTTON_BOXES,
    FieldLattice,
    encode_field_mask,
    detect_hud_buttons,
    render_hud_button_mask,
)


def _write_field_split(  # noqa: PLR0913
    root: Path,
    count: int = 4,
    *,
    with_lattice: bool = True,
    ignore_nd_wall: bool = False,
    split_name: str | None = None,
    coc_data_dir: Path | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    masks_dir = root / "masks"
    masks_dir.mkdir(exist_ok=True)
    img_dir = (coc_data_dir / "raw_imgs") if coc_data_dir is not None else (root / "imgs")
    img_dir.mkdir(parents=True, exist_ok=True)
    image_root = "raw_imgs" if coc_data_dir is not None else "imgs"

    records: list[dict[str, Any]] = []
    lat = FieldLattice.from_center(800.0, 450.0, 22.0)
    play = np.where(
        lat.render_diamond_mask((64, 128), screen_hw=(900, 1600)), MASK_POS, MASK_NEG
    ).astype(np.uint8)
    fill_val = MASK_IGNORE if ignore_nd_wall else MASK_NEG
    no_dep = np.full((64, 128), fill_val, dtype=np.uint8)
    wall = np.full((64, 128), fill_val, dtype=np.uint8)
    if not ignore_nd_wall:
        no_dep[20:30, 40:60] = MASK_POS
        wall[32:40, 50:70] = MASK_POS
    mask_rgb = encode_field_mask(play, no_dep, wall)

    ids: list[str] = []
    for idx in range(count):
        rec_id = f"rec_{root.name}_{idx}"
        ids.append(rec_id)
        img_name = f"{rec_id}.png"
        mask_name = f"{rec_id}_mask.png"
        arr = np.full((64, 128, 3), 40 + idx * 10, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_dir / img_name)
        Image.fromarray(mask_rgb, mode="RGB").save(masks_dir / mask_name)
        records.append({
            "id": rec_id,
            "image": img_name,
            "mask": mask_name,
            "lattice": (
                {"period": lat.period, "u0": lat.u0, "v0": lat.v0} if with_lattice else None
            ),
            "has_red_line": not ignore_nd_wall,
            "anchor": "both_red" if with_lattice else "none",
            "source": root.name,
        })

    payload = {
        "version": 1,
        "channels": list(FIELD_CHANNELS),
        "image_root": image_root,
        "mask_root": "masks",
        "records": records,
    }
    (root / "labels.json").write_text(json.dumps(payload), encoding="utf-8")
    if split_name is not None:
        (root / split_name).write_text("\n".join(ids[:2]) + "\n", encoding="utf-8")
    return root


def test_field_dataset_loads_and_resolves_paths(tmp_path: Path) -> None:
    """Verify image/mask tensor shapes, fallback path resolution, split filtering, and lattices."""
    coc_dir = tmp_path / "coc"
    ds_dir = _write_field_split(
        tmp_path / "real_set",
        count=4,
        with_lattice=False,
        ignore_nd_wall=True,
        split_name="val.txt",
        coc_data_dir=coc_dir,
    )
    ds = FieldDataset(
        labels_path=ds_dir / "labels.json",
        coc_data_dir=coc_dir,
        image_size=(64, 128),
        out_stride=4,
        split_file=ds_dir / "val.txt",
    )
    assert len(ds) == 2
    img, targets, valid, lat_gt = ds[0]
    assert img.shape == (3, 64, 128)
    assert img.dtype == torch.float32
    assert 0.0 <= float(img.min()) <= float(img.max()) <= 1.0
    assert targets.shape == (3, 16, 32)
    assert valid.shape == (3, 16, 32)
    assert float(valid[0].min()) == 1.0
    assert float(valid[1].max()) == 0.0
    assert float(valid[2].max()) == 0.0
    assert torch.equal(lat_gt, torch.zeros(4, dtype=torch.float32))


def test_field_datamodule_mixes_synth_and_real(tmp_path: Path) -> None:
    """Verify FieldDataModule converts OmegaConf types, mixes synth+real, and serves all splits."""
    synth_dir = _write_field_split(tmp_path / "synth", count=4, with_lattice=True)
    real_dir = _write_field_split(
        tmp_path / "real", count=4, with_lattice=True, split_name="train.txt"
    )
    val_dir = _write_field_split(tmp_path / "val", count=2, with_lattice=True)
    test_dir = _write_field_split(tmp_path / "eval" / "field", count=2, with_lattice=True)

    dm = FieldDataModule(
        coc_data_dir=str(tmp_path),
        synth_train_dirs=ListConfig([str(synth_dir)]),
        real_train_dirs=ListConfig([str(real_dir / "train.txt")]),
        val_sources=ListConfig([str(val_dir)]),
        test_sources=ListConfig([str(test_dir)]),
        real_share=0.35,
        eval_dir=str(tmp_path / "eval"),
        image_size=ListConfig([64, 128]),
        out_stride=4,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )
    assert isinstance(dm.hparams["synth_train_dirs"], list)
    assert isinstance(dm.hparams["image_size"], tuple)

    dm.setup("fit")
    dm.setup("test")
    dm.setup("predict")
    assert dm._train_sampler is not None
    train_batch = next(iter(dm.train_dataloader()))
    val_batch = next(iter(dm.val_dataloader()))
    test_batch = next(iter(dm.test_dataloader()))
    pred_batch = next(iter(dm.predict_dataloader()))
    for batch in (train_batch, val_batch, test_batch, pred_batch):
        assert len(batch) == 4
        assert batch[0].shape == (2, 3, 64, 128)


def test_field_datamodule_refuses_eval_basename_collision(tmp_path: Path) -> None:
    """Reject training datasets sharing an image filename with `eval_dir`."""
    eval_dir = _write_field_split(tmp_path / "eval" / "field", count=2)
    train_dir = _write_field_split(tmp_path / "train_dup", count=2)
    # Copy an eval image filename into train_dir's labels.
    eval_img = next((eval_dir / "imgs").glob("*.png"))
    dup_img = train_dir / "imgs" / eval_img.name
    dup_img.write_bytes(eval_img.read_bytes())
    payload = json.loads((train_dir / "labels.json").read_text(encoding="utf-8"))
    payload["records"][0]["image"] = eval_img.name
    (train_dir / "labels.json").write_text(json.dumps(payload), encoding="utf-8")

    dm = FieldDataModule(
        coc_data_dir=str(tmp_path),
        synth_train_dirs=[str(train_dir)],
        eval_dir=str(tmp_path / "eval"),
        image_size=(64, 128),
        batch_size=2,
        num_workers=0,
    )
    with pytest.raises(ValueError, match="share filenames"):
        dm.setup("fit")


def test_pseudo_label_geometric_clamp() -> None:
    """Verify `[3,47]`, `[2,48]`, and `y >= 727` clamp forces out-of-bounds pixels to MASK_NEG."""
    lat = FieldLattice.from_center(800.0, 450.0, 20.0)
    mh, mw = 288, 512
    # Start with all-POS and all-IGNORE to ensure both 255 and 128 outside bounds become 0.
    nd_in = np.full((mh, mw), MASK_POS, dtype=np.uint8)
    nd_in[0, 0] = MASK_IGNORE
    wall_in = np.full((mh, mw), MASK_POS, dtype=np.uint8)
    wall_in[0, 0] = MASK_IGNORE

    nd_out, wall_out = _apply_geometric_clamp(nd_in, wall_in, lat)
    buildable = lat.render_diamond_mask((mh, mw), screen_hw=(SCREEN_H, SCREEN_W), lo=3.0, hi=47.0)
    nd_bounds = lat.render_diamond_mask((mh, mw), screen_hw=(SCREEN_H, SCREEN_W), lo=2.0, hi=48.0)
    ys = (np.arange(mh, dtype=np.float32) + 0.5) * (SCREEN_H / mh)
    hud_bottom = (ys >= 727.0)[:, None]

    assert np.all(nd_out[(~nd_bounds) | hud_bottom] == MASK_NEG)
    assert np.all(wall_out[(~buildable) | hud_bottom] == MASK_NEG)
    assert np.all(nd_out[nd_bounds & (~hud_bottom)] == MASK_POS)
    assert np.all(wall_out[buildable & (~hud_bottom)] == MASK_POS)


def test_pseudo_label_loads_raw_lattice_frames_schema(tmp_path: Path) -> None:
    """Verify `_load_lattice_index` parses Windows paths, skips `/eval/`, and uses strict `<folder>/<stem>`."""
    lat_dir = tmp_path / "lattice"
    lat_dir.mkdir()
    sample = {
        "outcome": "read",
        "frames": [
            {
                "path": "F:\\coc\\raw\\screens\\20261205_attack_farming\\frame_a.png",
                "outcome": "fitted",
                "world": "day",
                "fit": {
                    "found": {
                        "period": 20.5,
                        "u0": 364.0,
                        "v0": 542.0,
                        "anchor_i": "red_line",
                        "anchor_j": "red_line",
                    }
                },
            },
            {
                "path": "F:/coc/raw/screens/20261205_attack_farming/frame_b.png",
                "outcome": "open_period",
                "world": "day",
                "fit": {},
            },
            {
                "path": "F:\\coc\\eval\\villages\\frames\\eval_frame.png",
                "outcome": "fitted",
                "world": "day",
                "fit": {
                    "found": {
                        "period": 20.0,
                        "u0": 400.0,
                        "v0": 500.0,
                        "anchor_i": "red_line",
                        "anchor_j": "red_line",
                    }
                },
            },
        ],
    }
    (lat_dir / "20261207_backfill.json").write_text(json.dumps(sample), encoding="utf-8")

    idx = _load_lattice_index(lat_dir)
    lat_a, anc_a = _extract_lattice(idx.get("20261205_attack_farming/frame_a"))
    assert anc_a == "both_red"
    assert lat_a is not None
    assert lat_a.period == pytest.approx(20.5)

    assert "frame_b" not in idx
    assert "frames/eval_frame" not in idx
    lat_b, anc_b = _extract_lattice(idx.get("20261205_attack_farming/frame_b"))
    assert lat_b is None
    assert anc_b == "open_period"


def test_pseudo_label_skips_night_frames(tmp_path: Path) -> None:
    """Verify night frames from both stem-keyed `worlds.tsv` and `raw/lattice/*.json` are skipped."""
    screens = tmp_path / "screens" / "20261206_attack_farming"
    screens.mkdir(parents=True)
    for name in ("day_ok.png", "tsv_night.png", "lat_world_night.png", "lat_outcome_night.png"):
        Image.new("RGB", (16, 16), (0, 0, 0)).save(screens / name)
    (screens / "worlds.tsv").write_text("day_ok\tday\ntsv_night\tnight\n", encoding="utf-8")

    lat_dir = tmp_path / "lattice"
    lat_dir.mkdir()
    (lat_dir / "lat.json").write_text(
        json.dumps({
            "frames": [
                {
                    "path": str(screens / "lat_world_night.png"),
                    "world": "night",
                    "outcome": "failed",
                },
                {
                    "path": str(screens / "lat_outcome_night.png"),
                    "world": "day",
                    "outcome": "night",
                },
            ]
        }),
        encoding="utf-8",
    )
    idx = _load_lattice_index(lat_dir)
    kept, skipped_eval, skipped_non_day = _collect_screen_paths(
        tmp_path / "screens",
        exclude_dirs=set(),
        eval_sigs=(set(), set(), set()),
        lattice_index=idx,
    )
    assert [p.name for p in kept] == ["day_ok.png"]
    assert skipped_eval == 0
    assert skipped_non_day == 3


def test_field_hydra_real_share_overrides() -> None:
    """Verify `field_v1` uses `real_share=0.35` and `field_v2`/`field_v2_lite` use `0.45`."""
    config_dir = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg_v1 = compose(config_name="train.yaml", overrides=["experiment=field_v1"])
        cfg_v2 = compose(config_name="train.yaml", overrides=["experiment=field_v2"])
        cfg_v2_lite = compose(config_name="train.yaml", overrides=["experiment=field_v2_lite"])
    assert float(cfg_v1.data.real_share) == pytest.approx(0.35)
    assert float(cfg_v2.data.real_share) == pytest.approx(0.45)
    assert float(cfg_v2_lite.data.real_share) == pytest.approx(0.45)


def test_field_datamodule_refuses_val_eval_basename_collision(tmp_path: Path) -> None:
    """Reject validation sources sharing an image filename with `eval_dir`."""
    eval_dir = _write_field_split(tmp_path / "eval" / "field", count=2)
    val_dir = _write_field_split(tmp_path / "val_dup", count=2)
    eval_img = next((eval_dir / "imgs").glob("*.png"))
    (val_dir / "imgs" / eval_img.name).write_bytes(eval_img.read_bytes())
    payload = json.loads((val_dir / "labels.json").read_text(encoding="utf-8"))
    payload["records"][0]["image"] = eval_img.name
    (val_dir / "labels.json").write_text(json.dumps(payload), encoding="utf-8")

    dm = FieldDataModule(
        coc_data_dir=str(tmp_path),
        val_sources=[str(val_dir)],
        eval_dir=str(tmp_path / "eval"),
        image_size=(64, 128),
        batch_size=2,
        num_workers=0,
    )
    with pytest.raises(ValueError, match="share filenames"):
        dm.setup("validate")


def test_run_pseudo_label_field_e2e(tmp_path: Path) -> None:
    """Verify end-to-end `run_pseudo_label_field` outputs, eval skip, and overwrite guard."""
    coc_dir = tmp_path / "coc"
    val_batch = coc_dir / "raw" / "screens" / "20261206_attack_farming"
    train_batch = coc_dir / "raw" / "screens" / "20261205_attack_farming"
    eval_dir = coc_dir / "eval" / "villages"
    lat_dir = coc_dir / "raw" / "lattice"
    for d in (val_batch, train_batch, eval_dir, lat_dir):
        d.mkdir(parents=True, exist_ok=True)

    Image.new("RGB", (64, 32), (80, 120, 80)).save(val_batch / "v1.png")
    Image.new("RGB", (64, 32), (90, 130, 90)).save(train_batch / "t1.png")
    Image.new("RGB", (64, 32), (100, 140, 100)).save(train_batch / "e1.png")
    Image.new("RGB", (64, 32), (100, 140, 100)).save(eval_dir / "e1.png")

    lat_entry = {
        "outcome": "fitted",
        "world": "day",
        "fit": {
            "found": {
                "period": 20.0,
                "u0": 400.0,
                "v0": 540.0,
                "anchor_i": "red_line",
                "anchor_j": "red_line",
            }
        },
    }
    (lat_dir / "lat.json").write_text(
        json.dumps({
            "frames": [
                {"path": str(val_batch / "v1.png"), **lat_entry},
                {"path": str(train_batch / "t1.png"), **lat_entry},
            ]
        }),
        encoding="utf-8",
    )

    net = FieldNet(
        num_channels=3,
        backbone="resnet18",
        pretrained=False,
        out_stride=4,
        fpn_channels=16,
        head_channels=8,
    )
    lit = FieldLitModule(net=net, image_size=(64, 128), out_stride=4, ema_decay=0.0)
    ckpt_path = tmp_path / "tiny.ckpt"
    torch.save({"state_dict": lit.state_dict()}, ckpt_path)

    out_dir = coc_dir / "labels" / "pseudo_test"
    config_dir = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(
            config_name="pseudo_label_field.yaml",
            overrides=[
                f"ckpt_path={ckpt_path}",
                f"paths.coc_data_dir={coc_dir}",
                f"out_dir={out_dir}",
                "image_size=[64,128]",
                "mask_size=[288,512]",
                "model.net.backbone=resnet18",
                "model.net.pretrained=false",
                "model.net.fpn_channels=16",
                "model.net.head_channels=8",
            ],
        )

    stats = run_pseudo_label_field(cfg)
    assert stats["skipped_eval"] == 1
    assert stats["kept_both_red"] == 2
    assert stats["train_count"] == 1
    assert stats["val_count"] == 1
    assert (out_dir / "labels.json").is_file()
    assert (out_dir / "train.txt").read_text(
        encoding="utf-8"
    ).strip() == "20261205_attack_farming/t1"
    assert (out_dir / "val.txt").read_text(
        encoding="utf-8"
    ).strip() == "20261206_attack_farming/v1"
    with Image.open(out_dir / "masks" / "20261205_attack_farming_t1.png") as m:
        assert m.size == (512, 288)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_pseudo_label_field(cfg)


def test_day_pseudo_labels_reject_the_night_experiment(tmp_path: Path) -> None:
    """Reject the incompatible geometry before creating the output directory."""
    config_dir = str(Path(__file__).resolve().parents[1] / "configs")
    dest = tmp_path / "invalid"
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(
            config_name="pseudo_label_field.yaml",
            overrides=[
                "experiment=field_night_v1",
                "model.net.pretrained=false",
                f"out_dir={dest.as_posix()}",
            ],
        )
    with pytest.raises(ValueError, match="home village"):
        run_pseudo_label_field(cfg)
    assert not dest.exists()


def test_field_v3_hydra_configs() -> None:
    """Verify `field_v3` and `field_v3_lite` Hydra composition and `FieldLitModule` instantiation."""
    config_dir = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg_v3 = compose(
            config_name="train.yaml",
            overrides=["experiment=field_v3", "model.net.pretrained=false"],
        )
        cfg_v3_lite = compose(
            config_name="train.yaml",
            overrides=["experiment=field_v3_lite", "model.net.pretrained=false"],
        )
    assert float(cfg_v3.data.real_share) == pytest.approx(0.45)
    assert float(cfg_v3_lite.data.real_share) == pytest.approx(0.45)
    assert list(cfg_v3.model.channel_weights) == [1.0, 2.5, 1.0]
    assert list(cfg_v3_lite.model.channel_weights) == [1.0, 2.5, 1.0]

    lit = instantiate(cfg_v3.model)
    assert isinstance(lit, FieldLitModule)
    assert lit._channel_weights == (1.0, 2.5, 1.0)


def _make_postprocess_fixture() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, FieldLattice, dict[str, np.ndarray]
]:
    """Build a synthetic 1600x900 screen and flip-TTA probabilities for `_postprocess_masks` tests."""
    screen = np.full((SCREEN_H, SCREEN_W, 3), 90, dtype=np.uint8)
    x0, y0, x1, y1 = HUD_BUTTON_BOXES["boost_hero"]
    screen[y0:y1, x0:x1] = (20, 20, 20)
    screen[y0 + 10 : y1 - 10, x0 + 12 : x1 - 12] = (100, 120, 220)

    yy, xx = np.mgrid[0:SCREEN_H, 0:SCREEN_W]
    iso_dist = np.abs(yy - 320.0) + 0.75 * np.abs(xx - 620.0)
    red_ring = (iso_dist >= 22.0) & (iso_dist <= 24.5)
    screen[red_ring] = (230, 30, 30)

    mh, mw = 288, 512
    lat = FieldLattice.from_center(800.0, 450.0, 22.0)
    nd_bounds = lat.render_diamond_mask((mh, mw), screen_hw=(SCREEN_H, SCREEN_W), lo=2.0, hi=48.0)

    active = detect_hud_buttons(screen)
    assert active["boost_hero"] is True
    btn_mask = render_hud_button_mask(active, (mh, mw))
    assert (btn_mask & nd_bounds).any()

    my, mx = np.mgrid[0:mh, 0:mw]
    sy_m = (my + 0.5) * (SCREEN_H / mh)
    sx_m = (mx + 0.5) * (SCREEN_W / mw)
    real_hole = (np.abs(sy_m - 320.0) + 0.75 * np.abs(sx_m - 620.0)) < 21.0
    false_hole = (np.abs(sy_m - 320.0) <= 10.0) & (np.abs(sx_m - 980.0) <= 10.0)
    large_courtyard = (np.abs(sy_m - 500.0) <= 30.0) & (np.abs(sx_m - 800.0) <= 30.0)

    p1 = np.full((3, mh, mw), 0.95, dtype=np.float32)
    p2 = np.full((3, mh, mw), 0.95, dtype=np.float32)
    for hole in (real_hole, false_hole, large_courtyard):
        p1[1, hole] = 0.05
        p2[1, hole] = 0.05
    fh_y, fh_x = np.nonzero(false_hole)
    p1[1, fh_y[0], fh_x[0]] = 0.45
    p2[1, fh_y[0], fh_x[0]] = 0.15

    ys = (np.arange(mh, dtype=np.float32) + 0.5) * (SCREEN_H / mh)
    hud_mask = (ys >= 727.0)[:, None] | btn_mask
    masks = {
        "nd_bounds": nd_bounds,
        "btn_mask": btn_mask,
        "hud_mask": hud_mask,
        "real_hole": real_hole,
        "false_hole": false_hole,
        "large_courtyard": large_courtyard,
        "red_ring": red_ring,
        "uncertain_yx": np.array([fh_y[0], fh_x[0]]),
    }
    return screen, p1, p2, lat, masks


def test_pseudo_label_clamp_hud_buttons_and_close_false_holes() -> None:
    """Verify `_postprocess_masks` HUD clamping, false-hole closing, and red-line-OFF guard."""
    screen, p1, p2, lat, m = _make_postprocess_fixture()
    uy, ux = int(m["uncertain_yx"][0]), int(m["uncertain_yx"][1])
    valid_fill = m["nd_bounds"] & (~m["hud_mask"])

    cfg_on = OmegaConf.create({
        "pos_thr": 0.85,
        "neg_thr": 0.15,
        "agree_tol": 0.15,
        "clamp_hud_buttons": True,
        "close_false_holes": True,
    })
    nd_on, wall_on, stats_on = _postprocess_masks(screen, p1, p2, lat, cfg_on)
    assert stats_on["hud_buttons_clamped"] == 1
    assert stats_on["real_holes_kept"] == 1
    assert stats_on["false_holes_closed"] == 1
    assert stats_on["ambiguous_holes_ignored"] == 1
    assert np.all(nd_on[m["btn_mask"]] == MASK_NEG)
    assert np.all(wall_on[m["btn_mask"]] == MASK_NEG)
    assert np.all(nd_on[m["real_hole"] & valid_fill] == MASK_NEG)
    assert np.all(nd_on[m["false_hole"] & valid_fill] == MASK_POS)
    assert np.all(nd_on[m["large_courtyard"] & valid_fill] == MASK_IGNORE)

    cfg_off = OmegaConf.create({
        "pos_thr": 0.85,
        "neg_thr": 0.15,
        "agree_tol": 0.15,
        "clamp_hud_buttons": False,
        "close_false_holes": False,
    })
    nd_off, wall_off, stats_off = _postprocess_masks(screen, p1, p2, lat, cfg_off)
    assert stats_off["hud_buttons_clamped"] == 0
    assert stats_off["false_holes_closed"] == 0
    assert np.all(nd_off[m["btn_mask"] & m["nd_bounds"]] == MASK_POS)
    assert np.all(wall_off[m["btn_mask"] & m["nd_bounds"]] == MASK_POS)
    assert np.all(nd_off[m["large_courtyard"]] == MASK_NEG)
    assert nd_off[uy, ux] == MASK_IGNORE

    screen_no_red = screen.copy()
    screen_no_red[m["red_ring"]] = (90, 90, 90)
    nd_no_red, _, stats_no_red = _postprocess_masks(screen_no_red, p1, p2, lat, cfg_on)
    assert stats_no_red["false_holes_closed"] == 0
    assert stats_no_red["ambiguous_holes_ignored"] == 0
    assert np.all(nd_no_red[m["large_courtyard"]] == MASK_NEG)
    assert nd_no_red[uy, ux] == MASK_IGNORE
