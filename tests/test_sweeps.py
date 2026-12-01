from pathlib import Path

from tests.helpers.run_command import run_command


def _common_overrides(tmp_path: Path, synthetic_mnist_dir: Path) -> list[str]:
    return [
        f"paths.data_dir={synthetic_mnist_dir}",
        "data.train_val_test_split=[128,32,32]",
        f"paths.log_dir={tmp_path}",
        f"hydra.sweep.dir={tmp_path}",
        "trainer.accelerator=cpu",
        "trainer.devices=1",
        "data.num_workers=0",
        "extras.print_config=false",
        "extras.enforce_tags=false",
        "logger=[]",
    ]


def test_experiments(tmp_path: Path, synthetic_mnist_dir: Path) -> None:
    """Run the MNIST experiment configs in fast_dev_run mode offline.

    The card experiments need the card data folder; `test_cards_pipeline`, `test_unit_icon_pipeline` and `test_screen_files` run them on stand-in data.
    """
    command = [
        "-m",
        "coc_vision.train",
        "-m",
        "experiment=glob(*,exclude=[cards,unit_icons,village,village_v2a,village_v2b,village_v4])",
        "++trainer.fast_dev_run=true",
        *_common_overrides(tmp_path, synthetic_mnist_dir),
    ]
    run_command(command)


def test_hydra_sweep(tmp_path: Path, synthetic_mnist_dir: Path) -> None:
    """Run a Hydra multirun sweep over learning rates offline."""
    command = [
        "-m",
        "coc_vision.train",
        "-m",
        "model.optimizer.lr=0.005,0.01",
        "++trainer.fast_dev_run=true",
        *_common_overrides(tmp_path, synthetic_mnist_dir),
    ]
    run_command(command)


def test_optuna_sweep(tmp_path: Path, synthetic_mnist_dir: Path) -> None:
    """Run an Optuna hyperparameter sweep offline."""
    command = [
        "-m",
        "coc_vision.train",
        "-m",
        "hparams_search=mnist_optuna",
        "hydra.sweeper.n_trials=2",
        "hydra.sweeper.sampler.n_startup_trials=1",
        "++trainer.fast_dev_run=true",
        *_common_overrides(tmp_path, synthetic_mnist_dir),
    ]
    run_command(command)
