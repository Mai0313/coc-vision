import io
from pathlib import Path

from PIL import Image
import numpy as np
import torch
import pytest
from omegaconf import OmegaConf

from coc_vision.data.card_datamodule import CardDataModule
from coc_vision.data.components.synth import (
    CARD_H,
    CARD_W,
    STYLES,
    SynthConfig,
    CardRenderer,
    degrade,
    style_for,
)
from coc_vision.data.components.units import load_units
from coc_vision.data.components.card_datasets import RealCards, SyntheticCards


def test_load_units_groups_ability_icons_and_keeps_villages_apart(coc_data_dir: Path) -> None:
    """A hero and its ability icon are one class; a name shared across villages is two."""
    units = load_units(coc_data_dir / "raw" / "art" / "icons" / "19.32.4")
    keys = [u.key for u in units]
    assert len(units) == 10
    assert [u.index for u in units] == list(range(10))
    warden = units[keys.index("day/Grand Warden")]
    assert len(warden.icons) == 2
    assert warden.data_ids == [28000002]
    babies = [u for u in units if u.en == "Baby Dragon"]
    assert sorted(u.world for u in babies) == ["day", "night"]
    assert warden.to_dict()["key"] == "day/Grand Warden"


@pytest.mark.parametrize(
    ("kind", "world", "name", "expected"),
    [
        ("heroes", "day", "Grand Warden", ["hero"]),
        ("troops", "night", "BB Baby Dragon", ["night"]),
        ("troops", "day", "Balloon Squad", ["squad"]),
        ("troops", "day", "Archer", ["troop"]),
        ("spells", "day", "Rage Spell", ["spell"]),
        ("siege_machines", "day", "Sky Wagon", ["siege"]),
        ("super_troops", "day", "Super Archer", ["super"]),
    ],
)
def test_style_for_kind(kind: str, world: str, name: str, expected: list[str]) -> None:
    """Each kind of unit is drawn in its kind's card style first."""
    assert style_for(kind, world, name) == expected


def test_style_for_event_units_mixes_styles() -> None:
    """Event units can be troops or spells, so they get more than one style."""
    styles = style_for("event", "day", "Ice Wizard")
    assert len(styles) > 1
    assert set(styles) <= set(STYLES)


def _always() -> SynthConfig:
    """Return a config that draws every overlay, to reach every drawing path."""
    return SynthConfig(
        p_header_on=1.0,
        p_count=1.0,
        p_clan_castle=1.0,
        p_hp_bar=1.0,
        p_level=1.0,
        p_equipment=1.0,
        p_equipment_hero=1.0,
        p_button=1.0,
        p_button_hero=1.0,
        p_button_night=1.0,
        p_exclamation=1.0,
        p_exclamation_siege=1.0,
        p_grey=1.0,
        p_zoom=1.0,
        p_lift=1.0,
    )


def test_renderer_draws_card_sized_rgb_for_every_kind(coc_data_dir: Path) -> None:
    """Every unit renders to the real crops' size, with all overlays and with none."""
    icons_dir = coc_data_dir / "raw" / "art" / "icons" / "19.32.4"
    units = load_units(icons_dir)
    icons = [Image.open(icons_dir / f) for u in units for f in u.icons]
    background = Image.new("RGB", (300, 200), (30, 80, 30))
    for config in (_always(), SynthConfig(p_level=0, p_count=0, p_other_style=1.0)):
        renderer = CardRenderer(icons, [background], ["no-such-font.ttf"], config)
        rng = np.random.default_rng(0)
        for unit in units:
            card = renderer.render(icons[0], unit.kind, unit.world, unit.name, rng)
            assert card.mode == "RGB"
            assert card.size == (CARD_W, CARD_H)


def test_renderer_is_deterministic_for_a_seed(coc_data_dir: Path) -> None:
    """The same seed draws the same card."""
    icons_dir = coc_data_dir / "raw" / "art" / "icons" / "19.32.4"
    icon = Image.open(next(icons_dir.rglob("*.png")))
    renderer = CardRenderer([icon])
    first = renderer.render(icon, "troops", "day", "Archer", np.random.default_rng(7))
    second = renderer.render(icon, "troops", "day", "Archer", np.random.default_rng(7))
    assert np.array_equal(np.asarray(first), np.asarray(second))


def test_degrade_keeps_size() -> None:
    """Blur, noise and JPEG keep the picture's size and mode."""
    img = Image.new("RGB", (CARD_W, CARD_H), (100, 150, 200))
    for seed in range(8):
        out = degrade(img, np.random.default_rng(seed))
        assert out.size == img.size
        assert out.mode == "RGB"


def test_synthetic_cards_cycle_through_units(coc_data_dir: Path) -> None:
    """Sample i shows unit i modulo the class count, as a [0, 1] tensor of the asked size."""
    icons_dir = coc_data_dir / "raw" / "art" / "icons" / "19.32.4"
    units = load_units(icons_dir)
    data = SyntheticCards(units, icons_dir, length=12, image_size=(64, 48))
    assert len(data) == 12
    for i in (0, 3, 11):
        x, y, world = data[i]
        assert x.shape == (3, 64, 48)
        assert 0.0 <= float(x.min()) <= float(x.max()) <= 1.0
        assert y == units[i % len(units)].index
        assert world == ("day", "night").index(units[y].world)


def test_synthetic_cards_with_seed_repeat(coc_data_dir: Path) -> None:
    """A seeded set returns the same picture for the same index (a fixed validation set)."""
    icons_dir = coc_data_dir / "raw" / "art" / "icons" / "19.32.4"
    units = load_units(icons_dir)
    data = SyntheticCards(units, icons_dir, length=4, image_size=(64, 48), seed=3)
    assert torch.equal(data[2][0], data[2][0])


def test_real_cards_skip_unknown_and_unlabelled(coc_data_dir: Path) -> None:
    """Cards whose label names no unit, or that have no label, are left out."""
    units = load_units(coc_data_dir / "raw" / "art" / "icons" / "19.32.4")
    cards = RealCards(coc_data_dir / "eval" / "battle_cards", units, image_size=(64, 48))
    assert len(cards) == 11
    assert cards.unknown == ["frame-a1_11"]
    x, y, world = cards[9]
    assert x.shape == (3, 64, 48)
    assert units[y].key == "night/BB Baby Dragon"
    assert world == 1


def test_datamodule_builds_sets_and_label_map(coc_data_dir: Path) -> None:
    """Train and validation are synthetic, test is the real cards, and the label map is complete."""
    dm = CardDataModule(
        icons_dir=str(coc_data_dir / "raw" / "art" / "icons" / "19.32.4"),
        cards_dir=str(coc_data_dir / "eval" / "battle_cards"),
        backgrounds_dir=str(coc_data_dir / "eval" / "battle_cards" / "frames"),
        background_box=(0, 0, 200, 150),
        image_size=(64, 48),
        train_size=16,
        val_per_class=2,
        batch_size=4,
    )
    assert dm.num_classes == 10
    dm.setup()
    assert isinstance(dm.data_test, RealCards)
    assert len(dm.data_val) == 20  # ty: ignore[invalid-argument-type]
    x, y, world = next(iter(dm.train_dataloader()))
    assert x.shape == (4, 3, 64, 48)
    assert y.shape == world.shape == (4,)
    assert next(iter(dm.val_dataloader()))[0].shape == (4, 3, 64, 48)
    assert next(iter(dm.test_dataloader()))[0].shape == (4, 3, 64, 48)
    assert next(iter(dm.predict_dataloader()))[0].shape == (4, 3, 64, 48)
    labels = dm.labels
    assert labels["game_version"] == "19.32.4"
    assert labels["input"]["height"] == 64
    assert [c["index"] for c in labels["classes"]] == list(range(10))
    assert {"key", "en", "zh", "world", "data_ids", "icons"} <= set(labels["classes"][0])


def test_datamodule_saves_plain_hyperparameters(coc_data_dir: Path) -> None:
    """Hydra containers become plain types, so a checkpoint loads with `weights_only=True`."""
    dm = CardDataModule(
        icons_dir=str(coc_data_dir / "raw" / "art" / "icons" / "19.32.4"),
        background_box=OmegaConf.create([0, 0, 10, 10]),
        fonts=OmegaConf.create(["no-such-font.ttf"]),
        image_size=OmegaConf.create([32, 24]),
        synth=OmegaConf.create({"icon_scale": [0.8, 1.2]}),  # ty: ignore[invalid-argument-type]
    )
    buffer = io.BytesIO()
    torch.save({"hparams": dict(dm.hparams)}, buffer)
    buffer.seek(0)
    hparams = torch.load(buffer, weights_only=True)["hparams"]
    assert hparams["synth"]["icon_scale"] == (0.8, 1.2)
    assert hparams["background_box"] == (0, 0, 10, 10)
    assert dm.synth.icon_scale == (0.8, 1.2)


def test_datamodule_tests_on_synthetic_cards_without_real_ones(coc_data_dir: Path) -> None:
    """Without real cards, testing and prediction fall back to the synthetic validation set."""
    dm = CardDataModule(
        icons_dir=str(coc_data_dir / "raw" / "art" / "icons" / "19.32.4"), image_size=(32, 24)
    )
    dm.setup()
    assert dm.data_test is dm.data_val


def test_datamodule_requires_setup(coc_data_dir: Path) -> None:
    """Asking for a loader before `setup()` is an error."""
    dm = CardDataModule(icons_dir=str(coc_data_dir / "raw" / "art" / "icons" / "19.32.4"))
    with pytest.raises(RuntimeError, match="setup"):
        dm.train_dataloader()


def test_datamodule_refuses_backgrounds_inside_eval(coc_data_dir: Path) -> None:
    """The test set never lends its screens as backgrounds."""
    with pytest.raises(ValueError, match="source"):
        CardDataModule(
            icons_dir=str(coc_data_dir / "raw" / "art" / "icons" / "19.32.4"),
            backgrounds_dir=str(coc_data_dir / "eval" / "battle_cards" / "frames"),
            eval_dir=str(coc_data_dir / "eval"),
        )
