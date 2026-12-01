import os
import json
import random
import shutil
import struct
from pathlib import Path
from collections.abc import Iterator

from PIL import Image, ImageDraw
from hydra import compose, initialize
import pytest
from omegaconf import DictConfig, open_dict
import rootutils
from hydra.core.global_hydra import GlobalHydra

_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


def _write_mnist_split(
    raw_dir: Path, images_name: str, labels_name: str, count: int, seed: int
) -> None:
    """Write synthetic MNIST IDX image and label files with a simple class signal."""
    rng = random.Random(seed)  # noqa: S311
    labels = bytes(i % 10 for i in range(count))
    image_chunks: list[bytes] = []
    for label in labels:
        pixels = bytearray(b & 0x1F for b in rng.randbytes(28 * 28))
        row_start = label * 28
        pixels[row_start : row_start + 28] = b"\xff" * 28
        image_chunks.append(bytes(pixels))

    (raw_dir / images_name).write_bytes(
        struct.pack(">IIII", 2051, count, 28, 28) + b"".join(image_chunks)
    )
    (raw_dir / labels_name).write_bytes(struct.pack(">II", 2049, count) + labels)


_SAVED_ENV: dict[str, str | None] = {}


def pytest_configure(config: pytest.Config) -> None:
    """Disable dotenv loading and clear proxy env vars before test collection."""
    _SAVED_ENV["PYTHON_DOTENV_DISABLED"] = os.environ.get("PYTHON_DOTENV_DISABLED")
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    for var in _PROXY_ENV_VARS:
        _SAVED_ENV[var] = os.environ.pop(var, None)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore original dotenv and proxy environment variables after the session."""
    for var, value in _SAVED_ENV.items():
        if value is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = value
    _SAVED_ENV.clear()


@pytest.fixture(scope="session")
def synthetic_mnist_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a session-scoped synthetic raw MNIST dataset directory for offline tests."""
    base_dir = tmp_path_factory.mktemp("mnist_data")
    raw_dir = base_dir / "MNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    _write_mnist_split(
        raw_dir, "train-images-idx3-ubyte", "train-labels-idx1-ubyte", count=160, seed=42
    )
    _write_mnist_split(
        raw_dir, "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte", count=32, seed=43
    )
    return base_dir


@pytest.fixture(scope="package")
def cfg_train_global(synthetic_mnist_dir: Path) -> DictConfig:
    """Compose a default offline Hydra training config for tests."""
    with initialize(config_path="../configs"):
        cfg = compose(config_name="train.yaml", return_hydra_config=True, overrides=[])

        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
            cfg.paths.data_dir = str(synthetic_mnist_dir)
            cfg.data.train_val_test_split = [128, 32, 32]
            cfg.data.batch_size = 32
            cfg.trainer.max_epochs = 1
            cfg.trainer.accelerator = "cpu"
            cfg.trainer.devices = 1
            cfg.data.num_workers = 0
            cfg.data.pin_memory = False
            cfg.extras.print_config = False
            cfg.extras.enforce_tags = False
            cfg.logger = None

    return cfg


@pytest.fixture(scope="package")
def cfg_eval_global(synthetic_mnist_dir: Path) -> DictConfig:
    """Compose a default offline Hydra evaluation config for tests."""
    with initialize(config_path="../configs"):
        cfg = compose(config_name="eval.yaml", return_hydra_config=True, overrides=["ckpt_path=."])

        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
            cfg.paths.data_dir = str(synthetic_mnist_dir)
            cfg.data.train_val_test_split = [128, 32, 32]
            cfg.data.batch_size = 32
            cfg.trainer.max_epochs = 1
            cfg.trainer.accelerator = "cpu"
            cfg.trainer.devices = 1
            cfg.data.num_workers = 0
            cfg.data.pin_memory = False
            cfg.extras.print_config = False
            cfg.extras.enforce_tags = False
            cfg.logger = None

    return cfg


@pytest.fixture(scope="package")
def cfg_predict_global(synthetic_mnist_dir: Path) -> DictConfig:
    """Compose a default offline Hydra prediction config for tests."""
    with initialize(config_path="../configs"):
        cfg = compose(
            config_name="predict.yaml", return_hydra_config=True, overrides=["ckpt_path=."]
        )

        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
            cfg.paths.data_dir = str(synthetic_mnist_dir)
            cfg.data.train_val_test_split = [128, 32, 32]
            cfg.data.batch_size = 32
            cfg.trainer.accelerator = "cpu"
            cfg.trainer.devices = 1
            cfg.data.num_workers = 0
            cfg.data.pin_memory = False
            cfg.extras.print_config = False
            cfg.extras.enforce_tags = False
            cfg.logger = None

    return cfg


@pytest.fixture(scope="package")
def cfg_export_global() -> DictConfig:
    """Compose a default offline Hydra ONNX export config for tests."""
    with initialize(config_path="../configs"):
        cfg = compose(
            config_name="export.yaml", return_hydra_config=True, overrides=["ckpt_path=."]
        )

        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
            cfg.extras.print_config = False
            cfg.extras.enforce_tags = False

    return cfg


@pytest.fixture
def cfg_train(cfg_train_global: DictConfig, tmp_path: Path) -> Iterator[DictConfig]:
    """Provide an isolated training config writing outputs and logs into tmp_path."""
    cfg = cfg_train_global.copy()
    assert isinstance(cfg, DictConfig)

    with open_dict(cfg):
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)

    yield cfg

    GlobalHydra.instance().clear()


@pytest.fixture
def cfg_eval(cfg_eval_global: DictConfig, tmp_path: Path) -> Iterator[DictConfig]:
    """Provide an isolated evaluation config writing outputs and logs into tmp_path."""
    cfg = cfg_eval_global.copy()
    assert isinstance(cfg, DictConfig)

    with open_dict(cfg):
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)

    yield cfg

    GlobalHydra.instance().clear()


@pytest.fixture
def cfg_predict(cfg_predict_global: DictConfig, tmp_path: Path) -> Iterator[DictConfig]:
    """Provide an isolated prediction config writing outputs and logs into tmp_path."""
    cfg = cfg_predict_global.copy()
    assert isinstance(cfg, DictConfig)

    with open_dict(cfg):
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.output_path = str(tmp_path / "predictions.pt")

    yield cfg

    GlobalHydra.instance().clear()


@pytest.fixture
def cfg_export(cfg_export_global: DictConfig, tmp_path: Path) -> Iterator[DictConfig]:
    """Provide an isolated ONNX export config writing outputs and logs into tmp_path."""
    cfg = cfg_export_global.copy()
    assert isinstance(cfg, DictConfig)

    with open_dict(cfg):
        cfg.paths.output_dir = str(tmp_path)
        cfg.paths.log_dir = str(tmp_path)
        cfg.output_path = str(tmp_path / "model.onnx")

    yield cfg

    GlobalHydra.instance().clear()


_FAKE_UNITS = [
    # (world, kind, name, en, ability, data_id, size)
    ("day", "troops", "Archer", "Archer", False, 4000001, (143, 166)),
    ("day", "troops", "Balloon Squad", "Balloon Squad", False, 4000090, (166, 166)),
    ("day", "troops", "Baby Dragon", "Baby Dragon", False, 4000023, (166, 166)),
    ("day", "super_troops", "Super Archer", "Super Archer", False, 4000061, (166, 166)),
    ("day", "spells", "Rage Spell", "Rage Spell", False, 26000002, (166, 167)),
    ("day", "siege_machines", "Sky Wagon", "Sky Wagon", False, 4000140, (116, 181)),
    ("day", "heroes", "Grand Warden", "Grand Warden", False, 28000002, (166, 220)),
    ("day", "heroes", "Grand Warden", "Grand Warden", True, 28000002, (166, 220)),
    ("day", "event", "Ice Wizard", "Ice Wizard", False, 4000040, (166, 166)),
    ("night", "troops", "BB Baby Dragon", "Baby Dragon", False, 4000041, (166, 166)),
    ("night", "heroes", "BB Battle Machine", "Battle Machine", False, 28000003, (166, 166)),
]


def _fake_icon(size: tuple[int, int], seed: int) -> Image.Image:
    """Draw a transparent icon whose colours and shapes tell its unit apart."""
    rng = random.Random(seed)  # noqa: S311
    icon = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(icon)
    w, h = size
    for _ in range(4):
        colour = (rng.randrange(256), rng.randrange(256), rng.randrange(256), 255)
        x0, y0 = rng.randrange(w // 2), rng.randrange(h // 2)
        draw.ellipse((x0, y0, x0 + w // 2, y0 + h // 2), fill=colour)
    return icon


@pytest.fixture(scope="session")
def coc_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a stand-in for the card data folder: icons with a manifest, and labelled cards."""
    root = tmp_path_factory.mktemp("coc_data")
    icons_dir = root / "raw" / "art" / "icons" / "19.32.4"
    manifest = []
    for i, (world, kind, name, en, ability, data_id, size) in enumerate(_FAKE_UNITS):
        file = f"{world}/{kind}/{name.replace(' ', '_')}{'_ability' if ability else ''}.png"
        (icons_dir / file).parent.mkdir(parents=True, exist_ok=True)
        _fake_icon(size, seed=i).save(icons_dir / file)
        manifest.append({
            "file": file,
            "world": world,
            "kind": kind,
            "ability": ability,
            "name": name,
            "en": en,
            "zh": f"zh-{en}",
            "data_id": data_id,
            "export": f"icon_{i}",
        })
    (icons_dir / "manifest.json").write_text(
        json.dumps({"game_version": "19.32.4", "icons": manifest}), encoding="utf-8"
    )

    cards_dir = root / "eval" / "battle_cards"
    (cards_dir / "cards").mkdir(parents=True)
    (cards_dir / "frames").mkdir()
    Image.new("RGB", (400, 300), (40, 90, 40)).save(cards_dir / "frames" / "frame.png")
    records, truth = [], {}
    labelled = [(m["file"], m["world"], m["en"]) for m in manifest]
    for i, (file, world, en) in enumerate([*labelled, (manifest[0]["file"], "day", "Mystery")]):
        card = f"frame-a1_{i}"
        icon = Image.open(icons_dir / str(file)).resize((108, 108))
        crop = Image.new("RGB", (112, 153), (70, 140, 210))
        crop.paste(icon, (2, 40), icon)
        crop.save(cards_dir / "cards" / f"{card}.png")
        records.append({
            "card": card,
            "frame": "frame-a1",
            "box": [0, 735, 112, 888],
            "world": world,
        })
        truth[card] = en
    records.append({
        "card": "unlabelled",
        "frame": "frame-a1",
        "box": [0, 0, 1, 1],
        "world": "day",
    })
    (cards_dir / "cards.json").write_text(json.dumps(records), encoding="utf-8")
    (cards_dir / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def coc_screens_dir(tmp_path_factory: pytest.TempPathFactory, coc_data_dir: Path) -> Path:
    """Create a stand-in data folder with labelled screens and a background screen.

    It holds the stand-in icons, a day battle screen with three cards (the third of a unit no class knows) and a night one with two, cards 121 px apart from centre 200, one more card with no label, and a labelled menu screen with an Archer tile, a tile of a unit no class knows and a box with no unit.
    """
    root = tmp_path_factory.mktemp("coc_screens")
    shutil.copytree(coc_data_dir / "raw" / "art" / "icons", root / "raw" / "art" / "icons")
    icons_dir = root / "raw" / "art" / "icons" / "19.32.4"
    manifest = json.loads((icons_dir / "manifest.json").read_text(encoding="utf-8"))["icons"]
    files = {(m["world"], m["en"]): m["file"] for m in manifest}
    frames = root / "eval" / "battle_cards" / "frames"
    frames.mkdir(parents=True)
    screens = {
        "screen-day": ("day", ["Archer", "Rage Spell", "Mystery"]),
        "screen-night": ("night", ["Baby Dragon", "Battle Machine"]),
    }
    records, truth = [], {}
    for frame, (world, names) in screens.items():
        image = Image.new("RGB", (1600, 900), (60, 110, 60))
        for k, en in enumerate(names):
            centre = 200 + 121 * k
            icon = Image.open(icons_dir / files.get((world, en), files["day", "Archer"]))
            icon = icon.convert("RGBA").resize((108, 108))
            card = Image.new("RGB", (108, 145), (70, 140, 210))
            card.paste(icon, (0, 30), icon)
            image.paste(card, (centre - 54, 743))
            records.append({
                "card": f"{frame}_{k}",
                "frame": frame,
                "box": [centre - 56, 735, centre + 56, 888],
                "world": world,
                "centre": centre,
            })
            truth[f"{frame}_{k}"] = en
        image.save(frames / f"{frame}.png")
    records.append({
        "card": "unlabelled",
        "frame": "screen-day",
        "box": [900, 735, 1012, 888],
        "world": "day",
        "centre": 956,
    })
    (frames / "worlds.tsv").write_text("screen-day\tday\nscreen-night\tnight\n", encoding="utf-8")
    (root / "eval" / "battle_cards" / "cards.json").write_text(
        json.dumps(records), encoding="utf-8"
    )
    (root / "eval" / "battle_cards" / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    backgrounds = root / "raw" / "screens" / "20261130_scout_farming"
    backgrounds.mkdir(parents=True)
    noise = random.Random(7).randbytes(1600 * 900 * 3)  # noqa: S311
    Image.frombytes("RGB", (1600, 900), noise).save(backgrounds / "scout.png")
    exams = root / "eval" / "menus" / "frames"
    exams.mkdir(parents=True)
    menu = Image.new("RGB", (800, 600), (100, 70, 50))
    tile = Image.open(icons_dir / files["day", "Archer"]).convert("RGBA").resize((100, 100))
    menu.paste(tile, (100, 150), tile)
    menu.save(exams / "menu.png")
    boxes = [
        {"box": [100, 150, 200, 250], "unit": "Archer", "style": "tile"},
        {"box": [300, 150, 400, 250], "unit": "Mystery", "style": "tile"},
        {"box": [500, 150, 520, 250], "unit": None, "style": "tile"},
    ]
    labels = {"screens": [{"file": "menu.png", "screen": "army", "world": "day", "boxes": boxes}]}
    (root / "eval" / "menus" / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return root


@pytest.fixture
def cfg_cards(tmp_path: Path, coc_data_dir: Path) -> Iterator[DictConfig]:
    """Compose the card experiment on CPU with tiny sizes, reading the stand-in data folder."""
    with initialize(config_path="../configs"):
        cfg = compose(
            config_name="train.yaml", return_hydra_config=True, overrides=["experiment=cards"]
        )
        with open_dict(cfg):
            cfg.paths.root_dir = str(rootutils.find_root(indicator=".project-root"))
            cfg.paths.coc_data_dir = str(coc_data_dir)
            cfg.paths.output_dir = str(tmp_path)
            cfg.paths.log_dir = str(tmp_path)
            cfg.model.num_classes = 10
            cfg.model.net.pretrained = False
            cfg.data.image_size = [64, 48]
            cfg.data.train_size = 40
            cfg.data.val_per_class = 1
            cfg.data.batch_size = 8
            cfg.data.num_workers = 0
            cfg.data.pin_memory = False
            cfg.trainer.max_epochs = 1
            cfg.trainer.accelerator = "cpu"
            cfg.trainer.devices = 1
            cfg.trainer.precision = 32
            cfg.extras.print_config = False
            cfg.extras.enforce_tags = False
            cfg.logger = None
    yield cfg
    GlobalHydra.instance().clear()


# Stand-in buildings: (world, kind, name, class id, levels, footprint, variants, colour).
_FAKE_BUILDINGS = [
    ("day", "building", "Cannon", "Cannon_1-2", [1, 2], 3, ["base", "turret00"], (200, 60, 60)),
    ("day", "building", "Cannon", "Cannon_3", [3, 3], 3, ["base"], (230, 90, 40)),
    ("day", "building", "Town Hall", "Town_Hall_1", [1, 1], 4, ["base"], (60, 60, 220)),
    ("day", "building", "Builders Hut", "Builders_Hut_1", [1, 1], 2, ["base"], (60, 200, 60)),
    ("night", "building", "BB Cannon", "BB_Cannon_1", [1, 1], 2, ["base"], (250, 250, 0)),
    (
        "day",
        "wall",
        "Wall",
        "Wall_1",
        [1, 1],
        1,
        ["post", "link1", "link2", "link3"],
        (90, 90, 90),
    ),
    ("day", "trap", "Bomb", "Bomb_1", [1, 1], 1, ["base"], (0, 0, 0)),
    ("day", "obstacle", "Pine Tree", "Pine_Tree_1", [1, 1], 2, ["base"], (20, 120, 20)),
    ("day", "decoration", "Flag", "Flag_1", [1, 1], None, ["base"], (250, 250, 250)),
]


def _diamond(tiles: int, colour: tuple[int, int, int], units: int = 56) -> Image.Image:
    """Draw a footprint diamond `tiles` wide whose top corner is the picture's top centre."""
    w, h = tiles * units, round(tiles * units * 0.75)
    image = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(image).polygon(
        [(w / 2, 0), (w, h / 2), (w / 2, h), (0, h / 2)], fill=(*colour, 255)
    )
    return image


@pytest.fixture(scope="session")
def coc_village_dir(tmp_path_factory: pytest.TempPathFactory, coc_screens_dir: Path) -> Path:
    """Add stand-in buildings, a ground and a labelled village screen to a copy of the screens folder.

    Each building picture is its footprint's diamond, anchored on its top corner, so a building's box is its footprint's.
    """
    root = tmp_path_factory.mktemp("coc_village")
    shutil.copytree(coc_screens_dir, root, dirs_exist_ok=True)
    folder = root / "raw" / "art" / "buildings" / "19.32.4"
    images = []
    for world, kind, name, class_id, levels, tiles, variants, colour in _FAKE_BUILDINGS:
        for variant in variants:
            file = f"{world}/{kind}/{name}/{class_id}__{variant}.png"
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            _diamond(tiles or 1, colour).save(folder / file)
            images.append({
                "file": file,
                "world": world,
                "kind": kind,
                "name": name,
                "en": name,
                "zh": None,
                "data_id": 1000000 + len(images),
                "class_id": class_id,
                "levels": levels,
                "variant": variant,
                "footprint": [tiles, tiles] if tiles else None,
                "anchor": [(tiles or 1) * 28, 0],
                "export": class_id.lower(),
            })
    ground = Image.new("RGBA", (3039, 2282), (90, 150, 60, 255))
    ground.save(folder / "ground.png")
    images.append({
        "file": "ground.png",
        "world": "day",
        "kind": "ground",
        "name": "HomeDefault",
        "en": None,
        "zh": None,
        "data_id": None,
        "class_id": "ground_1",
        "levels": [1, 1],
        "variant": "base",
        "footprint": None,
        "anchor": [1520, 1141],
        "export": "ground",
    })
    (folder / "manifest.json").write_text(
        json.dumps({"game_version": "19.32.4", "tile_units": 56, "images": images}),
        encoding="utf-8",
    )
    exams = root / "eval" / "villages" / "frames"
    exams.mkdir(parents=True)
    screen = Image.new("RGB", (1600, 900), (90, 150, 60))
    hall = _diamond(4, (60, 60, 220)).resize((104, 78))
    screen.paste(hall, (700, 300), hall)
    screen.save(exams / "village.png")
    boxes = [
        {"box": [700, 300, 804, 378], "unit": "Town_Hall_1", "style": "4x4"},
        {"box": [100, 100, 150, 140], "unit": None, "style": "2x2"},
    ]
    labels = {
        "screens": [{"file": "village.png", "screen": "village", "world": "day", "boxes": boxes}]
    }
    (root / "eval" / "villages" / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return root
