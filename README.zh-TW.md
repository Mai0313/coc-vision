<div align="center" markdown="1">

# Lightning Hydra Template

[![PyPI version](https://img.shields.io/pypi/v/lightning-hydra-template.svg)](https://pypi.org/project/lightning-hydra-template/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/lightning-hydra-template/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/lightning-hydra-template) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/lightning-hydra-template/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/lightning-hydra-template/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/lightning-hydra-template.svg)](https://github.com/Mai0313/lightning-hydra-template/graphs/contributors)

</div>

以 `uv` 管理的通用 PyTorch Lightning + Hydra 深度學習專案模板，結合 [Mai0313/repo_template](https://github.com/Mai0313/repo_template) 的開發工具鏈與 CI 基礎，以及 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) 的訓練架構與可執行的 MNIST 範例。

> [!IMPORTANT]
> 這是一個模板倉庫。請點擊 [使用此模板](https://github.com/Mai0313/lightning-hydra-template/generate) 建立您自己的倉庫，而非直接在此倉庫開發。

其他語言: [English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

## 從模板建立新專案

1. 在 GitHub 上點擊 [使用此模板](https://github.com/Mai0313/lightning-hydra-template/generate)（或 clone 此倉庫）建立您的專案倉庫。
2. 更新 `pyproject.toml`、`src/lightning_hydra_template/`、`configs/` 中的 `_target_` 路徑、`mkdocs.yml`、README 與工作流程中的套件與專案識別名稱。完整更名與初始化清單請見 [AGENTS.md](https://github.com/Mai0313/lightning-hydra-template/blob/main/AGENTS.md)。
3. 以您自己的 `LightningDataModule`、`LightningModule` 與 Hydra 設定檔替換內建的 MNIST 範例。

## 環境設定（`uv`）

PyTorch wheel 透過互斥的 extra（`cu132` 與 `cpu`）選擇，請依您的機器環境執行對應指令：

- **NVIDIA GPU（Linux / Windows，CUDA 13.2）**：透過 `pytorch-cu132` 安裝，支援 CUDA 12.8+ GPU（包含 RTX 5090 / Blackwell `sm_120`），需搭配 NVIDIA 驅動 R580+（建議 R595+）。

    ```bash
    uv sync --extra cu132
    ```

- **純 CPU（測試、CI、無 GPU 機器）**：

    ```bash
    uv sync --extra cpu
    ```

- **ONNX 匯出與驗證（選用）**：加上 `--extra onnx` 以一併安裝 `onnx`、`onnxscript` 與 `onnxruntime`：

    ```bash
    uv sync --extra cu132 --extra onnx
    # 或純 CPU 環境：
    uv sync --extra cpu --extra onnx
    ```

> [!WARNING]
> 使用 `uv run` 時務必加上 `--no-sync`（或 `--extra cu132` / `--extra cpu`），或先啟用 `.venv`。直接執行不帶 extra 的 `uv run` 會重新將 `.venv` 同步回 PyPI 預設套件，覆蓋已安裝的 PyTorch 版本。

## 執行訓練

透過 `train` 指令啟動訓練，並可在命令列覆寫任何 Hydra 設定值：

```bash
# 預設執行（MNIST 範例）
uv run --no-sync train

# CPU 快速開發測試
uv run --no-sync train trainer=cpu +trainer.fast_dev_run=true

# GPU 訓練與自訂超參數
uv run --no-sync train trainer=gpu trainer.max_epochs=20 model.optimizer.lr=1e-4

# 使用實驗預設檔或除錯預設檔
uv run --no-sync train experiment=example
uv run --no-sync train debug=fdr

# 從 checkpoint 接續訓練
uv run --no-sync train ckpt_path=/path/to/last.ckpt
```

## 執行評估

使用 `evaluate` 指令評估已訓練的 checkpoint：

```bash
uv run --no-sync evaluate ckpt_path=/path/to/checkpoint.ckpt
```

## 執行推論

使用 `predict` 指令對已訓練的 checkpoint 執行批次推論：

```bash
uv run --no-sync predict ckpt_path=/path/to/checkpoint.ckpt
```

預設會將預測結果寫入 Hydra 輸出目錄下的 `predictions.pt`；可覆寫 `output_path=/path/to/out.pt` 指定輸出路徑，或設為 `output_path=null` 略過寫檔。

## ONNX 與 TensorRT 匯出

將已訓練的 checkpoint 匯出為支援動態 batch size 的 ONNX 模型，並自動透過 `onnxruntime` 進行數值一致性驗證（需安裝 `--extra onnx`）：

```bash
uv run --no-sync export ckpt_path=/path/to/checkpoint.ckpt
```

TensorRT engine 綁定目標機器的硬體與驅動版本，因此 `.onnx` 是可攜的匯出產物；請在目標 NVIDIA 機器（例如 Windows RTX 5090 主機）上使用 `trtexec` 建置 engine：

```bash
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
```

## 超參數搜尋

可使用 Hydra multirun（`-m`）進行網格搜尋，或搭配內建的 Optuna 設定進行貝氏最佳化：

```bash
# Hydra multirun 網格搜尋
uv run --no-sync train -m data.batch_size=32,64 model.optimizer.lr=0.001,0.0005

# Optuna 超參數搜尋
uv run --no-sync train -m hparams_search=mnist_optuna experiment=example
```

## 擴充至自訂任務

物件偵測等新任務可直接套用現有目錄結構，無需重新組織：

- **資料**：將自訂 `Dataset` 與變動大小標註用的 `collate_fn` 放在 `src/lightning_hydra_template/data/components/`，並於 `src/lightning_hydra_template/data/` 以 `LightningDataModule` 封裝（包含供 `predict` 使用的 `predict_dataloader`）。

- **模型與匯出**：將純 `nn.Module` backbone 與 head 放在 `src/lightning_hydra_template/models/components/`，讓 `export` 可直接追蹤匯出；並於 `src/lightning_hydra_template/models/` 的 `LightningModule` 內實作訓練、驗證、`predict_step` 與指標記錄（例如 `torchmetrics` 的 `MeanAveragePrecision`）。

- **設定檔**：在 `configs/data/`、`configs/model/` 與 `configs/experiment/` 新增對應的 YAML 設定檔。

- **選用套件**：視任務需求以 `uv` 安裝額外依賴，例如：

    ```bash
    uv add "torchmetrics[detection]"
    ```

## 貢獻

開發環境、測試、程式碼檢查、文件、CI 與發佈流程請見 [CONTRIBUTING.md](https://github.com/Mai0313/lightning-hydra-template/blob/main/.github/CONTRIBUTING.md)。

## 授權與致謝

本專案採用 MIT 授權 — 詳見 [LICENSE](https://github.com/Mai0313/lightning-hydra-template/blob/main/LICENSE)。

訓練架構、Hydra 設定佈局與 MNIST 範例改編自 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template)（`Copyright (c) 2021 ashleve`）。
