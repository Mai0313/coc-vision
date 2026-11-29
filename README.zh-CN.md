<div align="center" markdown="1">

# Lightning Hydra Template

[![PyPI version](https://img.shields.io/pypi/v/lightning-hydra-template.svg)](https://pypi.org/project/lightning-hydra-template/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/lightning-hydra-template) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/lightning-hydra-template/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/lightning-hydra-template/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/lightning-hydra-template.svg)](https://github.com/Mai0313/lightning-hydra-template/graphs/contributors)

</div>

使用 `uv` 管理的通用 PyTorch Lightning + Hydra 深度学习项目模板，结合 [Mai0313/repo_template](https://github.com/Mai0313/repo_template) 的开发工具链与 CI 基础，以及 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) 的训练架构与可运行的 MNIST 示例。

> [!IMPORTANT]
> 这是一个模板仓库。请点击 [使用此模板](https://github.com/Mai0313/lightning-hydra-template/generate) 创建您自己的仓库，而不是直接在此仓库开发。

其他语言: [English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

## 从模板创建新项目

1. 在 GitHub 上点击 [使用此模板](https://github.com/Mai0313/lightning-hydra-template/generate)（或 clone 此仓库）创建您的项目仓库。
2. 更新 `pyproject.toml`、`src/lightning_hydra_template/`、`configs/` 中的 `_target_` 路径、`mkdocs.yml`、README 与工作流中的包与项目标识名称。完整重命名与初始化清单请参阅 [AGENTS.md](https://github.com/Mai0313/lightning-hydra-template/blob/main/AGENTS.md)。
3. 用您自己的 `LightningDataModule`、`LightningModule` 与 Hydra 配置文件替换内置的 MNIST 示例。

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

- **数据**：将自定义 `Dataset` 与可变尺寸标注用的 `collate_fn` 放在 `src/lightning_hydra_template/data/components/`，并在 `src/lightning_hydra_template/data/` 中用 `LightningDataModule` 封装（包含供 `predict` 使用的 `predict_dataloader`）。

- **模型与导出**：将纯 `nn.Module` backbone 与 head 放在 `src/lightning_hydra_template/models/components/`，使 `export` 可直接追踪导出；在 `src/lightning_hydra_template/models/` 的 `LightningModule` 内实现训练、验证、`predict_step` 与指标记录（例如 `torchmetrics` 的 `MeanAveragePrecision`）。

- **配置文件**：在 `configs/data/`、`configs/model/` 与 `configs/experiment/` 添加对应的 YAML 配置文件。

- **可选依赖**：按任务需求用 `uv` 安装额外依赖，例如：

    ```bash
    uv add "torchmetrics[detection]"
    ```

## 贡献

开发环境、测试、代码检查、文档、CI 与发布流程请参阅 [CONTRIBUTING.md](https://github.com/Mai0313/lightning-hydra-template/blob/main/.github/CONTRIBUTING.md)。

## 许可与致谢

本项目采用 MIT 许可 — 详见 [LICENSE](https://github.com/Mai0313/lightning-hydra-template/blob/main/LICENSE)。

训练架构、Hydra 配置布局与 MNIST 示例改编自 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template)（`Copyright (c) 2021 ashleve`）。
