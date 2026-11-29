<div align="center" markdown="1">

# CoC Vision

[![PyPI version](https://img.shields.io/pypi/v/coc-vision.svg)](https://pypi.org/project/coc-vision/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/coc-vision) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/coc-vision/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/coc-vision/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/coc-vision.svg)](https://github.com/Mai0313/coc-vision/graphs/contributors)

</div>

为 [Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 识别《部落冲突》战斗卡片的分类器，以 PyTorch Lightning + Hydra 训练、以 `uv` 管理。项目由 [Mai0313/lightning-hydra-template](https://github.com/Mai0313/lightning-hydra-template) 创建，保留其 MNIST 示例作为模板的端到端检查。

其他语言: [English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

## 环境配置（`uv`）

PyTorch wheel 通过互斥的 extra（`cu132` 与 `cpu`）选择，请按您的机器环境运行对应命令：

- **NVIDIA GPU（Linux / Windows，CUDA 13.2）**：通过 `pytorch-cu132` 安装，支持 CUDA 12.8+ GPU（包括 RTX 5090 / Blackwell `sm_120`），需搭配 NVIDIA 驱动 R580+（推荐 R595+）。

    ```bash
    uv sync --extra cu132
    ```

- **纯 CPU（测试、CI、无 GPU 机器）**：

    ```bash
    uv sync --extra cpu
    ```

- **ONNX 导出与验证（可选）**：附加 `--extra onnx` 以一并安装 `onnx`、`onnxscript` 与 `onnxruntime`：

    ```bash
    uv sync --extra cu132 --extra onnx
    # 或纯 CPU 环境：
    uv sync --extra cpu --extra onnx
    ```

> [!WARNING]
> 使用 `uv run` 时务必加上 `--no-sync`（或 `--extra cu132` / `--extra cpu`），或先激活 `.venv`。直接运行不带 extra 的 `uv run` 会重新将 `.venv` 同步回 PyPI 默认包，覆盖已安装的 PyTorch 版本。

## 战斗卡片分类器

模型识别一张战斗卡片是哪个单位，覆盖两座村庄：每个单位一类（游戏版本 19.32.4 共 144 类），英雄与其技能图标算同一类。训练只用由单位图标画出的合成卡片，测试则用从真实战斗画面切下、人工标注的卡片。这些数据是游戏本身的美术，只留在自己的机器上，绝不进入此仓库；checkpoint、导出的模型与由它们画出的检视图也一样。

### 数据

训练与评估读取 `data/coc/`（git 会忽略）：

```text
data/coc/
├── icons/19.32.4/   每个单位图标一张透明 PNG，由游戏文件绘出，以及列出每张图标的文件、村庄（world）、种类、名称与数据 id 的 manifest.json
└── cardrec/
    ├── cards.json   每张真实卡片：切自哪张战斗画面、位置框与村庄
    ├── truth.json   卡片 id 对应单位英文名称，经人工确认
    ├── cards/       真实卡片切图（112 x 153，切自 1600 x 900 的战斗画面）
    └── frames/      那些战斗画面；其战场区域用来填合成卡片周围的背景
```

训练只需要 `icons/`；没有 `cardrec/` 时改用合成卡片测试，没有 `frames/` 时合成背景改为噪声。数据要放在别处时，每台机器在 `configs/local/default.yaml`（git 会忽略）设置一次路径，或单次运行传 `paths.coc_data_dir=...`：

```yaml
# @package _global_
paths:
  coc_data_dir: D:/coc-data
```

### 训练

```bash
uv sync --extra cu132 --extra onnx --all-groups
uv run --no-sync train experiment=cards
```

第一次运行会把 ResNet18 的 ImageNet 权重下载到 torch 的缓存，需要联网一次。合成卡片由 `data.num_workers` 个进程在 CPU 上绘制，训练速度取决于这一步，所以在 CPU 有余裕时尽量给多：默认 8 适合多数机器，下方约十分钟的那次训练在 24 核 CPU 上用 `data.num_workers=16`。张数与等级用系统字体绘制：Windows 的 Impact、Arial Black、Arial Bold、Segoe UI Black，或多数 Linux 上的 DejaVu Sans Bold，都不存在时改用 Pillow 自带字体。换成其他字体时，合成卡片会和训练现有模型时的 Windows 版本略有不同。

在 RTX 5090 上一次训练约十分钟，并记录到 TensorBoard，可用 `uv run --no-sync tensorboard --logdir logs/train/runs` 实时观看。训练结束时会以最佳 checkpoint 在真实卡片上测试。该次运行的输出目录（`logs/train/runs/<time>/`）会有 checkpoint、`card_report.json`（整体与各单位的 top-1、top-3 准确率，以及混淆清单）与 `card_review.png`，后者列出真实类别概率最低的真实卡片（认错的排最前）与模型对每张的前三名猜测。

### 评估

对任一 checkpoint 生成同样的报告与检视图：

```bash
uv run --no-sync evaluate data=cards model=cards trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
```

### 导出

生成 `coc-cards.onnx` 与旁边的标签对照 `coc-cards.labels.json`，并检查 ONNX Runtime 与 PyTorch 在每张真实卡片上的答案一致：

```bash
uv run --no-sync export data=cards model=cards ckpt_path=/path/to/checkpoint.ckpt input_shape=[1,3,176,128] output_path=/path/to/coc-cards.onnx
```

### 使用模型

ONNX 模型的输入是卡片切图（在 1600x900 战斗画面上以卡片中心左右各 56 px、y 735 到 888 切下），缩放到 128x176，以 RGB 除以 255 排成 `(batch, 3, 176, 128)`，输出每一类一个 logit。标签对照按输出顺序列出每一类的英文与中文名称、所属村庄（`world`）、游戏数据 id 与图标；取最高 logit 前，只保留画面上那座村庄的类别。

## 运行训练

通过 `train` 命令启动训练，并可在命令行覆盖任意 Hydra 配置项：

```bash
# 默认运行（MNIST 示例）
uv run --no-sync train

# CPU 快速开发测试
uv run --no-sync train trainer=cpu +trainer.fast_dev_run=true

# GPU 训练与自定义超参数
uv run --no-sync train trainer=gpu trainer.max_epochs=20 model.optimizer.lr=1e-4

# 使用实验预设或调试预设
uv run --no-sync train experiment=example
uv run --no-sync train debug=fdr

# 从 checkpoint 恢复训练
uv run --no-sync train ckpt_path=/path/to/last.ckpt
```

## 运行评估

使用 `evaluate` 命令评估已训练的 checkpoint：

```bash
uv run --no-sync evaluate ckpt_path=/path/to/checkpoint.ckpt
```

## 运行推理

使用 `predict` 命令对已训练的 checkpoint 运行批量推理：

```bash
uv run --no-sync predict ckpt_path=/path/to/checkpoint.ckpt
```

默认会将预测结果保存到 Hydra 输出目录下的 `predictions.pt`；可覆盖 `output_path=/path/to/out.pt` 指定保存路径，或设为 `output_path=null` 跳过写入磁盘。

## ONNX 与 TensorRT 导出

将已训练的 checkpoint 导出为支持动态 batch size 的 ONNX 模型，并自动通过 `onnxruntime` 进行数值一致性校验（需安装 `--extra onnx`）：

```bash
uv run --no-sync export ckpt_path=/path/to/checkpoint.ckpt
```

TensorRT engine 绑定目标机器的硬件与驱动版本，因此 `.onnx` 是可移植的导出产物；请在目标 NVIDIA 机器（例如 Windows RTX 5090 主机）上使用 `trtexec` 构建 engine：

```bash
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
```

## 超参数搜索

可使用 Hydra multirun（`-m`）进行网格搜索，或配合内置的 Optuna 配置进行贝叶斯优化：

```bash
# Hydra multirun 网格搜索
uv run --no-sync train -m data.batch_size=32,64 model.optimizer.lr=0.001,0.0005

# Optuna 超参数搜索
uv run --no-sync train -m hparams_search=mnist_optuna experiment=example
```

## 扩展至自定义任务

目标检测等新任务可直接融入现有目录结构，无需重新组织：

- **数据**：将自定义 `Dataset` 与可变尺寸标注用的 `collate_fn` 放在 `src/coc_vision/data/components/`，并在 `src/coc_vision/data/` 中用 `LightningDataModule` 封装（包含供 `predict` 使用的 `predict_dataloader`）。

- **模型与导出**：将纯 `nn.Module` backbone 与 head 放在 `src/coc_vision/models/components/`，使 `export` 可直接追踪导出；在 `src/coc_vision/models/` 的 `LightningModule` 内实现训练、验证、`predict_step` 与指标记录（例如 `torchmetrics` 的 `MeanAveragePrecision`）。

- **配置文件**：在 `configs/data/`、`configs/model/` 与 `configs/experiment/` 添加对应的 YAML 配置文件。

- **可选依赖**：按任务需求用 `uv` 安装额外依赖，例如：

    ```bash
    uv add "torchmetrics[detection]"
    ```

## 贡献

开发环境、测试、代码检查、文档、CI 与发布流程请参阅 [CONTRIBUTING.md](https://github.com/Mai0313/coc-vision/blob/main/.github/CONTRIBUTING.md)。

## 许可与致谢

本项目采用 MIT 许可 — 详见 [LICENSE](https://github.com/Mai0313/coc-vision/blob/main/LICENSE)。

训练架构、Hydra 配置布局与 MNIST 示例改编自 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template)（`Copyright (c) 2021 ashleve`）。
