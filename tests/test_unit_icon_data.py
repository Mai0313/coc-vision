from pathlib import Path

from PIL import Image
import pytest

from coc_vision.data.components.units import load_units
from coc_vision.data.unit_icon_datamodule import UnitIconDataModule
from coc_vision.data.components.screen_synth import BAND_TOP, ScreenConfig
from coc_vision.data.components.unit_icon_datasets import (
    ScreenFolder,
    BattleScreens,
    LabelledScreens,
    SyntheticScreens,
    collate_screens,
)


def _screens(coc_screens_dir: Path, length: int, screen: ScreenConfig) -> SyntheticScreens:
    icons_dir = coc_screens_dir / "raw" / "art" / "icons" / "19.32.4"
    return SyntheticScreens(
        load_units(icons_dir),
        icons_dir,
        length=length,
        image_size=(160, 288),
        backgrounds=[coc_screens_dir / "raw" / "screens" / "20261130_scout_farming" / "scout.png"],
        background_box=(0, 60, 1600, 700),
        screen=screen,
        seed=3,
    )


def test_battle_screens_label_every_card_on_the_row(coc_screens_dir: Path) -> None:
    """Every box of a battle screen is a card body on the row, labelled with a unit of the screen's village."""
    dataset = _screens(coc_screens_dir, 12, ScreenConfig(p_menu=0.0))
    units = dataset.units
    boxes = 0
    for i in range(len(dataset)):
        image, target, world, _ = dataset[i]
        assert image.shape == (3, 160, 288)
        assert dataset[i][1]["boxes"].equal(target["boxes"])  # a seeded set repeats itself
        for (x1, y1, x2, y2), label in zip(
            target["boxes"].tolist(), target["labels"].tolist(), strict=True
        ):
            assert 0 <= x1 < x2 <= 1
            assert (y1, y2) == pytest.approx((743 / 900, 888 / 900))
            assert 24 / 1600 <= x2 - x1 <= 108 / 1600 + 1e-6
            assert units[label].world == ("day", "night")[world]
            boxes += 1
    assert boxes > len(dataset)


def test_a_card_the_screen_cuts_off_keeps_its_visible_part(coc_screens_dir: Path) -> None:
    """A card at the left edge is boxed from the edge, and a sliver too thin to read gets no box."""
    halved = _screens(coc_screens_dir, 4, ScreenConfig(p_menu=0.0, first_centre=(0, 1)))
    sliver = _screens(coc_screens_dir, 4, ScreenConfig(p_menu=0.0, first_centre=(-45, -44)))
    for i in range(4):
        boxes = halved[i][1]["boxes"] * 1600
        assert boxes[0].tolist()[0::2] == pytest.approx([0, 54])
        assert (sliver[i][1]["boxes"][:, 0] > 0).all()


def test_menu_screens_box_tiles_of_any_size_anywhere(coc_screens_dir: Path) -> None:
    """Menu screens carry unit tiles of many sizes above the battle band, each labelled with a unit of the screen's village."""
    dataset = _screens(coc_screens_dir, 8, ScreenConfig(p_menu=1.0))
    widths, tops = set(), []
    for i in range(len(dataset)):
        _, target, world, _ = dataset[i]
        for (x1, y1, x2, y2), label in zip(
            target["boxes"].tolist(), target["labels"].tolist(), strict=True
        ):
            assert 0 <= x1 < x2 <= 1
            assert 0 <= y1 < y2 <= 1
            assert dataset.units[label].world == ("day", "night")[world]
            widths.add(round((x2 - x1) * 1600, -1))
            tops.append(y1 * 900)
    assert len(widths) > 5
    assert min(tops) < BAND_TOP


def test_battle_screens_box_each_labelled_card_body(coc_screens_dir: Path) -> None:
    """Real battle screens carry each labelled card's body box, its unit, and the screen's village."""
    units = load_units(coc_screens_dir / "raw" / "art" / "icons" / "19.32.4")
    dataset = BattleScreens(coc_screens_dir / "eval" / "battle_cards", units, (160, 288))
    by_name = {(u.world, u.en): u.index for u in units}
    images, targets, worlds, metas = collate_screens([dataset[i] for i in range(len(dataset))])
    assert images.shape == (2, 3, 160, 288)
    assert [m["id"] for m in metas] == ["screen-day", "screen-night"]
    assert worlds.tolist() == [0, 1]
    assert metas[0]["screen"] == "battle"
    day, night = targets
    assert (day["boxes"][0] * 1600).tolist()[0::2] == pytest.approx([146, 254])
    assert (day["boxes"][0] * 900).tolist()[1::2] == pytest.approx([743, 888])
    # The card of a unit no class knows keeps its box with label -1; the unlabelled card is left out.
    assert day["labels"].tolist() == [by_name["day", "Archer"], by_name["day", "Rage Spell"], -1]
    assert night["labels"].tolist() == [
        by_name["night", "Baby Dragon"],
        by_name["night", "Battle Machine"],
    ]


def test_labelled_screens_read_boxes_units_and_styles(coc_screens_dir: Path) -> None:
    """A labelled screen carries its boxes in [0, 1], their units (-1 for none or an unknown one), its kind and each box's style."""
    units = load_units(coc_screens_dir / "raw" / "art" / "icons" / "19.32.4")
    by_name = {(u.world, u.en): u.index for u in units}
    dataset = LabelledScreens(coc_screens_dir / "eval" / "menus", units, (160, 288))
    _, target, world, meta = dataset[0]
    assert world == 0
    assert meta["screen"] == "army"
    assert meta["styles"] == ["tile", "tile", "tile"]
    assert target["labels"].tolist() == [by_name["day", "Archer"], -1, -1]
    assert (target["boxes"][0] * 800).tolist()[0::2] == pytest.approx([100, 200])
    assert (target["boxes"][0] * 600).tolist()[1::2] == pytest.approx([150, 250])


def test_screen_folder_takes_each_village_from_worlds_tsv(tmp_path: Path) -> None:
    """A screen named in worlds.tsv gets its village; any other gets the default one."""
    for name in ("a", "b", "c"):
        Image.new("RGB", (320, 180)).save(tmp_path / f"{name}.png")
    (tmp_path / "worlds.tsv").write_text("a\tnight\nb\t?\n", encoding="utf-8")
    dataset = ScreenFolder(tmp_path, (64, 96), default_world="day")
    samples = [dataset[i] for i in range(3)]
    assert [s[2] for s in samples] == [1, 0, 0]
    assert samples[0][3]["size"] == (320, 180)
    assert samples[0][1]["boxes"].shape == (0, 4)


def test_a_missing_predict_folder_only_stops_prediction(
    coc_screens_dir: Path, tmp_path: Path
) -> None:
    """Training and testing set up without the prediction folder; only prediction needs it."""
    datamodule = UnitIconDataModule(
        icons_dir=str(coc_screens_dir / "raw" / "art" / "icons" / "19.32.4"),
        battle_dir=str(coc_screens_dir / "eval" / "battle_cards"),
        predict_dir=str(tmp_path / "missing"),
    )
    datamodule.setup("fit")
    images, *_ = next(iter(datamodule.test_dataloader()))
    assert images.shape[0] == 2
    with pytest.raises(FileNotFoundError):
        datamodule.setup("predict")
