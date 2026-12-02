from pathlib import Path

from PIL import Image
import numpy as np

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
from coc_vision.data.components.unit_icon_datasets import to_tensor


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


def test_style_for_kind() -> None:
    """Each kind of unit is drawn in its kind's card style first."""
    cases = [
        ("heroes", "day", "Grand Warden", ["hero"]),
        ("troops", "night", "BB Baby Dragon", ["night"]),
        ("troops", "day", "Balloon Squad", ["squad"]),
        ("troops", "day", "Archer", ["troop"]),
        ("spells", "day", "Rage Spell", ["spell"]),
        ("siege_machines", "day", "Sky Wagon", ["siege"]),
        ("super_troops", "day", "Super Archer", ["super"]),
    ]
    for kind, world, name, expected in cases:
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


def test_to_tensor_resizes_and_scales() -> None:
    """`to_tensor` resizes an image to `(height, width)` and scales pixels to `[0, 1]`."""
    img = Image.new("RGBA", (32, 16), (255, 0, 128, 255))
    tensor = to_tensor(img, (24, 40))
    assert tensor.shape == (3, 24, 40)
    assert tensor.min().item() == 0.0
    assert tensor.max().item() == 1.0
