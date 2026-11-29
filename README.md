<div align="center" markdown="1">

# CoC Vision

[![PyPI version](https://img.shields.io/pypi/v/coc-vision.svg)](https://pypi.org/project/coc-vision/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/coc-vision) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/coc-vision/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/coc-vision/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/coc-vision.svg)](https://github.com/Mai0313/coc-vision/graphs/contributors)

</div>

A Clash of Clans battle-card classifier for [Mai0313/ai_coc](https://github.com/Mai0313/ai_coc), trained with PyTorch Lightning + Hydra and managed with `uv`. Built from [Mai0313/lightning-hydra-template](https://github.com/Mai0313/lightning-hydra-template), whose MNIST example stays as the template's end-to-end check.

Other Languages: [English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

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

## Battle-Card Classifier

The model tells which unit a battle card shows, for both villages: one class per unit (144 for game version 19.32.4), a hero and its ability icon counting as one. It trains only on synthetic cards drawn from the unit icons and is tested on hand-labelled cards cut from real battle screens. That data is the game's own art, so it stays on your machine and never enters this repository; neither do checkpoints, exported models or the review sheets drawn from them.

### The data

Training and evaluation read `data/coc/` (ignored by git):

```text
data/coc/
├── icons/19.32.4/   one transparent PNG per unit icon, rendered from the game's files, and manifest.json listing each icon's file, village (world), kind, names and data id
└── cardrec/
    ├── cards.json   each real card: the battle screen it was cut from, its box and its village
    ├── truth.json   card id to the unit's English name, checked by hand
    ├── cards/       the real card crops (112 x 153, cut from 1600 x 900 battle screens)
    └── frames/      those battle screens; their battlefield fills the background around synthetic cards
```

Training needs only `icons/`; without `cardrec/` the model is tested on synthetic cards, and without `frames/` synthetic backgrounds are noise. To keep the data elsewhere, set the path once per machine in `configs/local/default.yaml` (ignored by git), or pass `paths.coc_data_dir=...` for one run:

```yaml
# @package _global_
paths:
  coc_data_dir: D:/coc-data
```

### Train

```bash
uv sync --extra cu132 --extra onnx --all-groups
uv run --no-sync train experiment=cards
```

The first run downloads the ResNet18 ImageNet weights into torch's cache, so it needs the network once. Synthetic cards are drawn on the CPU by `data.num_workers` processes and that drawing sets the pace, so give it as many as the CPU can spare: the default 8 suits most machines, and the ten-minute run below used `data.num_workers=16` on a 24-core CPU. Counts and levels are drawn with system fonts: Impact, Arial Black, Arial Bold and Segoe UI Black from Windows, or DejaVu Sans Bold on most Linux systems, with Pillow's own font when none of them exists. Other fonts make the synthetic cards look a little different from the Windows ones the published model was trained on.

A run takes about ten minutes on an RTX 5090 and logs to TensorBoard; watch it with `uv run --no-sync tensorboard --logdir logs/train/runs`. Training ends by testing the best checkpoint on the real cards. The run's output directory (`logs/train/runs/<time>/`) then holds the checkpoints, `card_report.json` (top-1 and top-3 accuracy overall and per unit, and the confusions) and `card_review.png`, a sheet of the real cards with the lowest probability on their true unit (the wrong ones first) and the model's top three guesses for each.

### Evaluate

Write the same report and review sheet for any checkpoint:

```bash
uv run --no-sync evaluate data=cards model=cards trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
```

### Export

Write `coc-cards.onnx` and the label map `coc-cards.labels.json` beside it, and check that ONNX Runtime and PyTorch agree on every real card:

```bash
uv run --no-sync export data=cards model=cards ckpt_path=/path/to/checkpoint.ckpt input_shape=[1,3,176,128] output_path=/path/to/coc-cards.onnx
```

### Use the model

The ONNX model takes card crops (the card's centre plus or minus 56 px, y 735 to 888 on a 1600x900 battle screen) resized to 128x176, as RGB divided by 255 in a `(batch, 3, 176, 128)` tensor, and returns one logit per class. The label map lists each class in output order with its English and Chinese name, village (`world`), game data ids and icons; keep only the classes of the village on screen before taking the highest logit.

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

- **Data**: put custom `Dataset` classes and variable-size target `collate_fn` helpers under `src/coc_vision/data/components/`, wrapped by a `LightningDataModule` in `src/coc_vision/data/` (including `predict_dataloader` for `predict`).

- **Models & export**: keep pure `nn.Module` backbones and heads in `src/coc_vision/models/components/` so `export` can trace them directly, and implement training, validation, `predict_step`, and metrics (such as `torchmetrics`'s `MeanAveragePrecision`) inside a `LightningModule` in `src/coc_vision/models/`.

- **Configs**: add matching YAML files under `configs/data/`, `configs/model/`, and `configs/experiment/`.

- **Optional dependencies**: add task-specific packages with `uv`, for example:

    ```bash
    uv add "torchmetrics[detection]"
    ```

## Contributing

Development setup, testing, linting, documentation, CI, and release workflows are in [CONTRIBUTING.md](https://github.com/Mai0313/coc-vision/blob/main/.github/CONTRIBUTING.md).

## License & Attribution

Licensed under the MIT License — see [LICENSE](https://github.com/Mai0313/coc-vision/blob/main/LICENSE).

Training architecture, Hydra configuration layout, and the MNIST example are derived from [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) (`Copyright (c) 2021 ashleve`).
