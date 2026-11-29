import os
import random
import struct
from pathlib import Path
from collections.abc import Iterator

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
