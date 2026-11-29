<div align="center" markdown="1">

# Lightning Hydra Template

[![PyPI version](https://img.shields.io/pypi/v/lightning-hydra-template.svg)](https://pypi.org/project/lightning-hydra-template/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/lightning-hydra-template) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/lightning-hydra-template/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/lightning-hydra-template/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/lightning-hydra-template.svg)](https://github.com/Mai0313/lightning-hydra-template/graphs/contributors)

</div>

A task-agnostic PyTorch Lightning + Hydra deep learning template managed with `uv`, combining the tooling and CI foundation of [Mai0313/repo_template](https://github.com/Mai0313/repo_template) with the training architecture and working MNIST example of [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template).

> [!IMPORTANT]
> This is a template repository. Click [Use this template](https://github.com/Mai0313/lightning-hydra-template/generate) to create your own repository instead of developing directly here.

Other Languages: [English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

## Starting a New Project

1. Click [Use this template](https://github.com/Mai0313/lightning-hydra-template/generate) on GitHub (or clone this repository) to create your project repository.
2. Rename the package and project identity across `pyproject.toml`, `src/lightning_hydra_template/`, `configs/` `_target_` paths, `mkdocs.yml`, READMEs, and workflows. See [AGENTS.md](https://github.com/Mai0313/lightning-hydra-template/blob/main/AGENTS.md) for the complete rename and initialization checklist.
3. Replace the bundled MNIST example with your own `LightningDataModule`, `LightningModule`, and Hydra configs.

## Environment Setup (`uv`)

PyTorch wheels are selected via mutually exclusive extras (`cu132` and `cpu`). Choose the one that matches your machine:

- **NVIDIA GPU (Linux / Windows, CUDA 13.2)**: installs `pytorch-cu132` wheels supporting CUDA 12.8+ GPUs including RTX 5090 / Blackwell (`sm_120`). Requires NVIDIA driver R580+ (R595+ recommended).

    ```bash
    uv sync --extra cu132
    ```

- **CPU-only (tests, CI, CPU machines)**:

    ```bash
    uv sync --extra cpu
    ```

- **ONNX export & verification (optional)**: append `--extra onnx` to install `onnx`, `onnxscript`, and `onnxruntime` alongside your chosen PyTorch wheel variant:

    ```bash
    uv sync --extra cu132 --extra onnx
    # or for CPU-only:
    uv sync --extra cpu --extra onnx
    ```

> [!WARNING]
> Always pass `--no-sync` (or `--extra cu132` / `--extra cpu`) to `uv run`, or activate `.venv` first. Running plain `uv run` without an extra re-syncs `.venv` against PyPI defaults and removes the selected PyTorch wheel variant.

## Training

Run training with the `train` console entry point and override any Hydra config key on the command line:

```bash
# Default run (MNIST example)
uv run --no-sync train

# Fast dev run on CPU
uv run --no-sync train trainer=cpu +trainer.fast_dev_run=true

# GPU run with custom hyperparameters
uv run --no-sync train trainer=gpu trainer.max_epochs=20 model.optimizer.lr=1e-4

# Use an experiment preset or debug preset
uv run --no-sync train experiment=example
uv run --no-sync train debug=fdr

# Resume training from a checkpoint
uv run --no-sync train ckpt_path=/path/to/last.ckpt
```

## Evaluation

Evaluate a trained checkpoint with the `evaluate` entry point:

```bash
uv run --no-sync evaluate ckpt_path=/path/to/checkpoint.ckpt
```

## Prediction

Run batch inference on a trained checkpoint with the `predict` entry point:

```bash
uv run --no-sync predict ckpt_path=/path/to/checkpoint.ckpt
```

By default, predictions are saved to `predictions.pt` in the Hydra output directory; override `output_path=/path/to/out.pt` to choose a destination or `output_path=null` to skip writing to disk.

## ONNX & TensorRT Export

Export a trained checkpoint to ONNX with dynamic batch size and an automatic `onnxruntime` numerical parity check (requires `--extra onnx`):

```bash
uv run --no-sync export ckpt_path=/path/to/checkpoint.ckpt
```

TensorRT engines are hardware- and driver-specific, so `.onnx` is the portable export artifact; build the engine on the target NVIDIA machine (for example, a Windows RTX 5090 host) with `trtexec`:

```bash
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
```

## Hyperparameter Search

Run grid sweeps with Hydra multirun (`-m`) or Bayesian optimization with the bundled Optuna sweeper config:

```bash
# Hydra multirun grid sweep
uv run --no-sync train -m data.batch_size=32,64 model.optimizer.lr=0.001,0.0005

# Optuna hyperparameter search
uv run --no-sync train -m hparams_search=mnist_optuna experiment=example
```

## Extending to Custom Tasks

New tasks such as object detection fit into the existing layout without restructuring:

- **Data**: put custom `Dataset` classes and variable-size target `collate_fn` helpers under `src/lightning_hydra_template/data/components/`, wrapped by a `LightningDataModule` in `src/lightning_hydra_template/data/` (including `predict_dataloader` for `predict`).

- **Models & export**: keep pure `nn.Module` backbones and heads in `src/lightning_hydra_template/models/components/` so `export` can trace them directly, and implement training, validation, `predict_step`, and metrics (such as `torchmetrics`'s `MeanAveragePrecision`) inside a `LightningModule` in `src/lightning_hydra_template/models/`.

- **Configs**: add matching YAML files under `configs/data/`, `configs/model/`, and `configs/experiment/`.

- **Optional dependencies**: add task-specific packages with `uv`, for example:

    ```bash
    uv add "torchmetrics[detection]"
    ```

## Contributing

Development setup, testing, linting, documentation, CI, and release workflows are in [CONTRIBUTING.md](https://github.com/Mai0313/lightning-hydra-template/blob/main/.github/CONTRIBUTING.md).

## License & Attribution

Licensed under the MIT License — see [LICENSE](https://github.com/Mai0313/lightning-hydra-template/blob/main/LICENSE).

Training architecture, Hydra configuration layout, and the MNIST example are derived from [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) (`Copyright (c) 2021 ashleve`).
