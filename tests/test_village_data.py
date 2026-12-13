import json
import shutil
from pathlib import Path

from PIL import Image
import numpy as np
import torch
import pytest
from scripts.prepare_night_benchmark import prepare as prepare_night_benchmark

from coc_vision.models.detect_module import DetectLitModule
from coc_vision.data.components.units import load_units
from coc_vision.data.unit_icon_datamodule import UnitIconDataModule
from coc_vision.data.components.screen_synth import BAND_TOP, ScreenConfig
from coc_vision.models.components.detect_net import DetectNet
from coc_vision.data.components.village_synth import (
    Building,
    VillageConfig,
    VillageRenderer,
    build_hud,
    load_bubbles,
    load_buildings,
    _clean_additive_black_mattes,
)
from coc_vision.data.components.unit_icon_datasets import (
    LabelledScreens,
    SyntheticScreens,
    collate_screens,
)


def _buildings_dir(root: Path) -> Path:
    return root / "raw" / "art" / "buildings" / "19.32.4"


def test_classes_are_the_home_village_buildings(coc_village_dir: Path) -> None:
    """Every day building class becomes a class after the units, its variants its pictures; walls, traps, obstacles, decorations and the builder base do not."""
    classes = load_buildings(_buildings_dir(coc_village_dir), first_index=10)
    assert [b.class_id for b in classes] == [
        "Cannon_1-2",
        "Cannon_3",
        "Town_Hall_1",
        "Builders_Hut_1",
    ]
    assert [b.index for b in classes] == [10, 11, 12, 13]
    assert len(classes[0].pictures) == 2
    assert classes[0].label == "Cannon 1-2"
    assert classes[1].to_dict()["key"] == "day/Cannon_3"


def test_buildings_stand_on_the_lattice_inside_the_buildable_square(coc_village_dir: Path) -> None:
    """A building's box is its footprint's diamond at the screen's tile size, and every footprint lies inside lines 3 to 47 of the map."""
    folder = _buildings_dir(coc_village_dir)
    classes = load_buildings(folder, first_index=10)
    sizes = {b.index: b.footprint[0] for b in classes}
    config = VillageConfig(tile_px=(26.0, 26.0), centre_x=(800.0, 800.0), centre_y=(450.0, 450.0))
    renderer = VillageRenderer(folder, classes, config=config)
    found = 0
    for seed in range(8):
        _, boxes, labels = renderer.render(np.random.default_rng(seed))
        assert set(labels.tolist()) <= set(sizes) | {-1}
        for (x1, y1, x2, y2), label in zip(boxes.tolist(), labels.tolist(), strict=True):
            if label < 0 or x1 <= 0 or y1 <= 0 or x2 >= 1600 or y2 >= 900:
                continue
            n = sizes[label]
            assert x2 - x1 == pytest.approx(n * 26, abs=3)
            assert y2 - y1 == pytest.approx(n * 19.5, abs=3)
            # The map's centre is at (800, 450), and the 44-tile square is a diamond 22 tiles to each corner: both corners of the footprint's diamond lie in it.
            cx, cy = abs(x1 + x2 - 1600) / 2, abs(y1 + y2 - 900) / 2
            half_w, half_h = 22 * 26, 22 * 19.5
            assert (cx + (x2 - x1) / 2) / half_w + cy / half_h <= 1.02
            assert cx / half_w + (cy + (y2 - y1) / 2) / half_h <= 1.02
            found += 1
    assert found > 40


@pytest.mark.parametrize("p_packed", [0.0, 1.0])
def test_a_base_holds_one_town_hall_at_most(coc_village_dir: Path, p_packed: float) -> None:
    """Packed or scattered, a base holds about as many of each type as real bases do: never two Town Halls."""
    folder = _buildings_dir(coc_village_dir)
    classes = load_buildings(folder)
    hall = next(b.index for b in classes if b.name == "Town Hall")
    renderer = VillageRenderer(
        folder, classes, config=VillageConfig(p_packed=p_packed, min_visible=0.0)
    )
    halls = [
        int((renderer.render(np.random.default_rng(seed))[2] == hall).sum()) for seed in range(6)
    ]
    assert max(halls) == 1


def test_the_deploy_zone_marks_the_ground_around_buildings_only(coc_village_dir: Path) -> None:
    """The ground a battle forbids deploying on changes around the buildings, and the map's far corner stays as it was."""
    folder = _buildings_dir(coc_village_dir)
    classes = load_buildings(folder)

    def screen(p_zone: float) -> np.ndarray:
        config = VillageConfig(
            p_zone=p_zone, p_patch=0.0, zone_dark=(0.7, 0.7), tile_px=(26.0, 26.0)
        )
        image, _, _ = VillageRenderer(folder, classes, config=config).render(
            np.random.default_rng(3)
        )
        return np.asarray(image, np.int16)

    marked, plain = screen(1.0), screen(0.0)
    changed = np.abs(marked - plain).sum(-1) > 0
    assert changed.mean() > 0.01
    assert not changed[:20, :20].any()


def test_a_building_under_the_cover_is_not_charged_for(coc_village_dir: Path) -> None:
    """With the whole screen covered, no building keeps a class: what still shows is a box no detection is charged for."""
    folder = _buildings_dir(coc_village_dir)
    renderer = VillageRenderer(folder, load_buildings(folder))
    cover = np.ones((900, 1600), bool)
    _, boxes, labels = renderer.render(np.random.default_rng(0), cover=cover)
    assert len(boxes)
    assert (labels == -1).all()


def test_a_village_without_buildings_boxes_nothing(coc_village_dir: Path) -> None:
    """Menu and builder base screens draw the village's ground and clutter but no building."""
    folder = _buildings_dir(coc_village_dir)
    renderer = VillageRenderer(folder, load_buildings(folder))
    screen, boxes, labels = renderer.render(np.random.default_rng(0), buildings=False)
    assert screen.size == (1600, 900)
    assert boxes.shape == (0, 4)
    assert labels.shape == (0,)


def test_the_hud_is_what_every_frame_shares(tmp_path: Path) -> None:
    """Pixels that stay the same across frames make the HUD; the village under it and the card row's band do not."""
    rng = np.random.default_rng(0)
    paths = []
    for k in range(8):
        frame = rng.integers(0, 256, (900, 1600, 3), dtype=np.uint8)
        frame[10:60, 20:220] = (230, 40, 40)  # a button
        frame[800:850, 20:220] = (40, 230, 40)  # inside the card row's band
        paths.append(tmp_path / f"{k}.png")
        Image.fromarray(frame).save(paths[-1])
    hud = build_hud(paths)
    assert hud.shape == (900, 1600, 4)
    assert (hud[10:60, 20:220, 3] == 255).all()
    assert hud[10:60, 20:220, :3].tolist()[0][0] == [230, 40, 40]
    assert hud[300:600, 300:1300, 3].mean() < 0.05 * 255
    assert not hud[BAND_TOP:, :, 3].any()


def test_day_battle_screens_box_buildings_and_cards(coc_village_dir: Path) -> None:
    """A day battle screen boxes the village's buildings and the card row's units; a menu screen boxes only units."""
    icons_dir = coc_village_dir / "raw" / "art" / "icons" / "19.32.4"
    units = load_units(icons_dir)
    folder = _buildings_dir(coc_village_dir)
    buildings = load_buildings(folder, first_index=len(units))

    def screens(p_menu: float) -> SyntheticScreens:
        return SyntheticScreens(
            units,
            icons_dir,
            length=6,
            image_size=(160, 288),
            screen=ScreenConfig(p_menu=p_menu),
            seed=1,
            buildings=buildings,
            buildings_dir=folder,
        )

    battle, menu = screens(0.0), screens(1.0)
    building_boxes = unit_boxes = 0
    for i in range(len(battle)):
        _, target, world, _ = battle[i]
        labels = target["labels"]
        if world == 0:
            building_boxes += int((labels >= len(units)).sum())
        else:
            assert not (labels >= len(units)).any()
        unit_boxes += int(((labels >= 0) & (labels < len(units))).sum())
        assert not (menu[i][1]["labels"] >= len(units)).any()
    assert building_boxes > 10
    assert unit_boxes > 0


def test_building_exams_name_buildings_by_class(coc_village_dir: Path) -> None:
    """Village exam screens name each building by its class id and say they cover buildings only."""
    units = load_units(coc_village_dir / "raw" / "art" / "icons" / "19.32.4")
    buildings = load_buildings(_buildings_dir(coc_village_dir), first_index=len(units))
    exams = LabelledScreens(coc_village_dir / "eval" / "villages", units, (160, 288), buildings)
    _, target, world, meta = exams[0]
    hall = next(b.index for b in buildings if b.class_id == "Town_Hall_1")
    assert target["labels"].tolist() == [hall, -1]
    assert world == 0
    assert meta["scope"] == "buildings"
    assert meta["styles"] == ["4x4", "2x2"]


def test_the_datamodule_adds_building_classes_and_keeps_exams_out_of_the_hud(
    coc_village_dir: Path,
) -> None:
    """Building classes follow the units in the label map, and the HUD is never cut from a building exam's screen or a night screen."""
    data = UnitIconDataModule(
        icons_dir=str(coc_village_dir / "raw" / "art" / "icons" / "19.32.4"),
        buildings_dir=str(_buildings_dir(coc_village_dir)),
        building_exams_dir=str(coc_village_dir / "eval" / "villages"),
        hud_dirs=[
            str(coc_village_dir / "eval" / "battle_cards" / "frames"),
            str(coc_village_dir / "eval" / "villages" / "frames"),
        ],
    )
    units = len(load_units(coc_village_dir / "raw" / "art" / "icons" / "19.32.4"))
    assert data.num_classes == units + 4
    classes = data.labels["classes"]
    assert [c["kind"] for c in classes[units:]] == ["building"] * 4
    assert [p.stem for p in data._hud_frames()] == ["screen-day"]


def test_a_building_is_hidden_by_the_hud_only_when_the_hud_is_laid(coc_village_dir: Path) -> None:
    """A HUD covering the whole screen leaves no building charged when laid, and covers nothing when left off."""
    icons_dir = coc_village_dir / "raw" / "art" / "icons" / "19.32.4"
    units = load_units(icons_dir)
    folder = _buildings_dir(coc_village_dir)
    buildings = load_buildings(folder, first_index=len(units))
    hud = np.full((900, 1600, 4), 255, np.uint8)

    def charged(p_hud: float) -> int:
        screens = SyntheticScreens(
            units,
            icons_dir,
            length=4,
            image_size=(160, 288),
            screen=ScreenConfig(p_menu=0.0, p_hud=p_hud),
            seed=1,
            buildings=buildings,
            buildings_dir=folder,
            hud=hud,
        )
        return sum(int((screens[i][1]["labels"] >= len(units)).sum()) for i in range(len(screens)))

    assert charged(1.0) == 0
    assert charged(0.0) > 10


def test_a_background_or_hud_source_inside_eval_is_refused(coc_village_dir: Path) -> None:
    """The test set never lends its screens to the synthetic ones."""
    eval_dir = coc_village_dir / "eval"
    icons = str(coc_village_dir / "raw" / "art" / "icons" / "19.32.4")
    with pytest.raises(ValueError, match="source"):
        UnitIconDataModule(
            icons_dir=icons,
            eval_dir=str(eval_dir),
            hud_dirs=[str(eval_dir / "battle_cards" / "frames")],
        )
    with pytest.raises(ValueError, match="source"):
        UnitIconDataModule(
            icons_dir=icons,
            eval_dir=str(eval_dir),
            backgrounds_dir=str(eval_dir / "battle_cards" / "frames"),
        )
    UnitIconDataModule(
        icons_dir=icons,
        eval_dir=str(eval_dir),
        backgrounds_dir=str(coc_village_dir / "raw" / "screens" / "20261130_scout_farming"),
    )


def test_clean_additive_black_mattes_strips_large_opaque_patches_only() -> None:
    """Opaque black patches >= 200 px are converted to soft alpha while normal pixels remain."""
    rgba = np.zeros((60, 60, 4), dtype=np.uint8)
    # Normal dark structure (< 200 px) stays opaque.
    rgba[5:15, 5:15] = [1, 1, 1, 255]
    # Bright painted sprite stays opaque.
    rgba[5:25, 30:55] = [180, 120, 40, 255]
    # Large 20x20 opaque black additive-glow backing patch (400 px).
    rgba[30:50, 10:30] = [0, 0, 0, 255]
    cleaned = _clean_additive_black_mattes(rgba)
    assert cleaned[10, 10, 3] == 255
    assert cleaned[15, 40, 3] == 255
    assert cleaned[40, 20, 3] == 0


def test_night_labels_stay_on_their_own_world(coc_village_dir: Path, tmp_path: Path) -> None:
    """The same night sprite is background in v6 and a labelled building when opted in."""
    folder = tmp_path / "buildings"
    shutil.copytree(_buildings_dir(coc_village_dir), folder)
    day = load_buildings(folder)
    night = load_buildings(folder, len(day), world="night")
    with pytest.raises(ValueError, match="night ground"):
        VillageRenderer(folder, day + night)
    manifest = folder / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["images"].extend([
        {**pic, "world": "night"} for pic in data["images"] if pic["kind"] in ("wall", "ground")
    ])
    manifest.write_text(json.dumps(data), encoding="utf-8")
    config = VillageConfig(fill=(1, 1), tile_px=(25, 25), p_zone=0, min_visible=0.0)
    renderer = VillageRenderer(folder, day + night, config=config)
    seen = set()
    for i in range(8):
        _, _, labels = renderer.render(np.random.default_rng(i), world="night")
        seen.update(labels[labels >= 0].tolist())
    assert seen == {night[0].index}
    _, _, labels = renderer.render(np.random.default_rng(0), world="day")
    assert all(label < len(day) for label in labels)
    _, _, legacy = VillageRenderer(folder, day, config=config).render(
        np.random.default_rng(0), world="night"
    )
    assert all(label < 0 for label in legacy)


def test_bubbles_and_night_buildings_render_with_clean_boxes(
    coc_village_dir: Path, tmp_path: Path
) -> None:
    """Detectable bubbles add classes, overlays stay unboxed, and night buildings render unboxed."""
    bubbles_dir = tmp_path / "bubbles"
    (bubbles_dir / "day" / "collector").mkdir(parents=True)
    (bubbles_dir / "shared" / "notice").mkdir(parents=True)
    (bubbles_dir / "shared" / "event").mkdir(parents=True)
    for rel, colour in (
        ("day/collector/gold.png", (240, 200, 40, 255)),
        ("shared/notice/upgrade_available.png", (60, 220, 80, 255)),
        ("shared/event/calendar.png", (200, 60, 200, 255)),
    ):
        Image.new("RGBA", (56, 66), colour).save(bubbles_dir / rel)
    (bubbles_dir / "manifest.json").write_text(
        json.dumps({
            "bubbles": [
                {
                    "file": "day/collector/gold.png",
                    "world": "day",
                    "kind": "collector",
                    "class_id": "day_gold",
                    "name": "Gold",
                    "en": "Gold",
                    "zh": "金幣",
                    "full": False,
                    "anchor": [28, 41],
                    "size": [56, 66],
                },
                {
                    "file": "shared/notice/upgrade_available.png",
                    "world": "shared",
                    "kind": "notice",
                    "class_id": "upgrade_available",
                    "name": "UpgradeAvailable",
                    "en": None,
                    "zh": None,
                    "full": False,
                    "anchor": [28, 41],
                    "size": [56, 66],
                },
                {
                    "file": "shared/event/calendar.png",
                    "world": "shared",
                    "kind": "event",
                    "class_id": "event_calendar",
                    "name": "EventCalendar",
                    "en": None,
                    "zh": None,
                    "full": False,
                    "anchor": [26, 41],
                    "size": [52, 60],
                },
            ]
        }),
        encoding="utf-8",
    )
    icons_dir = coc_village_dir / "raw" / "art" / "icons" / "19.32.4"
    buildings_dir = _buildings_dir(coc_village_dir)
    dm = UnitIconDataModule(
        icons_dir=str(icons_dir), buildings_dir=str(buildings_dir), bubbles_dir=str(bubbles_dir)
    )
    units = load_units(icons_dir)
    buildings = load_buildings(buildings_dir, first_index=len(units))
    bubbles = load_bubbles(bubbles_dir, first_index=len(units) + len(buildings))
    # 1 day collector + 2 shared notice (`day` + `night`); event is overlay only.
    assert len(bubbles) == 3
    assert [b.key for b in bubbles] == [
        "day/bubble/day_gold",
        "day/bubble/upgrade_available",
        "night/bubble/upgrade_available",
    ]
    assert dm.num_classes == len(units) + len(buildings) + len(bubbles)

    renderer = VillageRenderer(buildings_dir, buildings, bubbles=bubbles, bubbles_dir=bubbles_dir)
    assert renderer.has_night is True
    # Day rendering includes both buildings and detectable bubbles.
    day_labels: list[int] = []
    for seed in range(8):
        _, _, lbl = renderer.render(np.random.default_rng(seed), world="day")
        day_labels.extend(lbl.tolist())
    assert any(idx >= len(units) + len(buildings) for idx in day_labels)
    # Night rendering renders night buildings as clutter (never boxed as building classes) and boxes night bubbles if present.
    _, _, night_lbl = renderer.render(np.random.default_rng(0), world="night")
    assert all(idx < 0 or idx >= len(units) + len(buildings) for idx in night_lbl.tolist())
    # The new classes must come after all v6 classes, including the shared bubbles.
    v7 = UnitIconDataModule(
        icons_dir=str(icons_dir),
        buildings_dir=str(buildings_dir),
        bubbles_dir=str(bubbles_dir),
        night_buildings=True,
    )
    entries = v7.labels["classes"]
    assert entries[:-1] == dm.labels["classes"]
    assert entries[-1]["key"] == "night/BB_Cannon_1"
    assert entries[-1]["index"] == dm.num_classes
    assert v7.num_classes == dm.num_classes + 1
    # Covered pasted bubbles emit -1 ignore boxes rather than leaving visible pixels unlabelled.
    covered_boxes, covered_lbl = renderer._place_bubbles(
        Image.new("RGB", (1600, 900)),
        [("Gold Mine", (300.0 + i * 80.0, 300.0, 380.0 + i * 80.0, 380.0)) for i in range(6)],
        np.ones((900, 1600), dtype=bool),
        np.random.default_rng(0),
        "day",
    )
    assert len(covered_boxes) > 0
    assert all(lbl == -1 for lbl in covered_lbl)


def test_prepare_night_benchmark_and_targeted_labelled_screens(tmp_path: Path) -> None:
    """`prepare_night_benchmark` joins battle openings and Clock Tower records and `LabelledScreens` resolves JSON `target` filters."""
    night_frames = tmp_path / "eval" / "night" / "frames"
    own_frames = tmp_path / "eval" / "night_own" / "frames"
    night_frames.mkdir(parents=True)
    own_frames.mkdir(parents=True)
    for folder, name in (
        (night_frames, "s1.png"),
        (night_frames, "s2.png"),
        (own_frames, "ct_plain.png"),
        (own_frames, "ct_sel.png"),
    ):
        Image.new("RGB", (160, 90)).save(folder / name)

    (tmp_path / "eval" / "night" / "labels.json").write_text(
        json.dumps({
            "screens": [
                {
                    "file": "s1.png",
                    "screen": "stage_1",
                    "world": "night",
                    "boxes": [{"box": [10, 10, 40, 40], "unit": "BB_Cannon_1", "style": "3x3"}],
                }
            ]
        }),
        encoding="utf-8",
    )
    (tmp_path / "eval" / "night" / "followup.json").write_text(
        json.dumps({
            "screens": [
                {
                    "file": "s2.png",
                    "screen": "stage_2",
                    "world": "night",
                    "boxes": [{"box": [20, 20, 50, 50], "unit": "Clock_Tower_10", "style": "4x4"}],
                }
            ]
        }),
        encoding="utf-8",
    )
    (tmp_path / "eval" / "night_own" / "clock_tower.json").write_text(
        json.dumps({
            "target": "Clock_Tower_10",
            "records": [
                {"file": "ct_plain.png", "selected": False, "box": [30, 20, 70, 60]},
                {"file": "ct_sel.png", "selected": True, "box": [35, 25, 75, 65]},
            ],
        }),
        encoding="utf-8",
    )

    prepare_night_benchmark(tmp_path)
    dest = tmp_path / "eval" / "night_benchmark"
    worlds_rows = (dest / "frames" / "worlds.tsv").read_text(encoding="utf-8").splitlines()
    assert worlds_rows == ["s1\tnight", "s2\tnight", "ct_plain\tnight", "ct_sel\tnight"]

    buildings = [
        Building(
            0, "BB_Cannon_1", "Cannon", "Cannon", None, "night", "building", [1, 1], [3, 3], []
        ),
        Building(
            1,
            "Clock_Tower_9",
            "Clock Tower",
            "Clock Tower",
            None,
            "night",
            "building",
            [9, 9],
            [4, 4],
            [],
        ),
        Building(
            2,
            "Clock_Tower_10",
            "Clock Tower",
            "Clock Tower",
            None,
            "night",
            "building",
            [10, 10],
            [4, 4],
            [],
        ),
    ]
    ds = LabelledScreens(dest, units=(), image_size=(36, 64), buildings=buildings)
    assert [item["screen"] for item in ds.items] == [
        "stage_1",
        "stage_2",
        "clock",
        "clock_selected",
    ]
    assert [item["target"] for item in ds.items] == [None, None, 2, 2]

    batch = collate_screens([ds[2]])
    net = DetectNet(num_classes=3, pretrained=False, max_detections=5, min_score=0.05)
    module = DetectLitModule(net=net, num_classes=3, optimizer=torch.optim.AdamW, scheduler=None)
    module.set_labels({"classes": [b.to_dict() for b in buildings]})
    boxes = torch.tensor([[[0.1, 0.1, 0.4, 0.4], [0.2, 0.2, 0.5, 0.5]]])
    scores = torch.tensor([[0.95, 0.90]])
    logits = torch.tensor([[[8.0, -4.0, -4.0], [-4.0, 8.0, -4.0]]])
    (frame,) = module._frames_of((boxes, scores, logits), batch)
    # Non-target Cannon (index 0) is dropped; alternate-level Clock Tower 9 (index 1) stays.
    assert frame.labels.tolist() == [1]

    # Duplicate filenames across benchmark sources fail cleanly.
    dup_root = tmp_path / "dup"
    shutil.copytree(tmp_path / "eval" / "night", dup_root / "eval" / "night")
    shutil.copytree(tmp_path / "eval" / "night_own", dup_root / "eval" / "night_own")
    (dup_root / "eval" / "night" / "followup.json").write_text(
        json.dumps({
            "screens": [{"file": "s1.png", "screen": "stage_2", "world": "night", "boxes": []}]
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Repeated frame"):
        prepare_night_benchmark(dup_root)
