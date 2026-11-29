<div align="center" markdown="1">

# CoC Vision

[![PyPI version](https://img.shields.io/pypi/v/coc-vision.svg)](https://pypi.org/project/coc-vision/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/coc-vision) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/coc-vision/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/coc-vision/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/coc-vision.svg)](https://github.com/Mai0313/coc-vision/graphs/contributors)

</div>

為 [Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 辨識《部落衝突》戰鬥卡片的分類器，以 PyTorch Lightning + Hydra 訓練、以 `uv` 管理。專案由 [Mai0313/lightning-hydra-template](https://github.com/Mai0313/lightning-hydra-template) 建立，保留其 MNIST 範例作為模板的端到端檢查。

其他語言: [English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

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

## 戰鬥卡片分類器

模型辨識一張戰鬥卡片是哪個單位，涵蓋兩座村莊：每個單位一類（遊戲版本 19.32.4 共 144 類），英雄與其技能圖示算同一類。訓練只用由單位圖示畫出的合成卡片，測試則用從真實戰鬥畫面切下、人工標註的卡片。這些資料是遊戲本身的美術，只留在自己的機器上，絕不進入此倉庫；checkpoint、匯出的模型與由它們畫出的檢視圖也一樣。

### 資料

訓練與評估讀取 `data/coc/`（git 會忽略）：

```text
data/coc/
├── icons/19.32.4/   每個單位圖示一張透明 PNG，由遊戲檔案繪出，以及列出每張圖示的檔案、村莊（world）、種類、名稱與資料 id 的 manifest.json
└── cardrec/
    ├── cards.json   每張真實卡片：切自哪張戰鬥畫面、位置框與村莊
    ├── truth.json   卡片 id 對應單位英文名稱，經人工確認
    ├── cards/       真實卡片切圖（112 x 153，切自 1600 x 900 的戰鬥畫面）
    └── frames/      那些戰鬥畫面；其戰場區域用來填合成卡片周圍的背景
```

訓練只需要 `icons/`；沒有 `cardrec/` 時改用合成卡片測試，沒有 `frames/` 時合成背景改為雜訊。資料要放在別處時，每台機器在 `configs/local/default.yaml`（git 會忽略）設定一次路徑，或單次執行傳 `paths.coc_data_dir=...`：

```yaml
# @package _global_
paths:
  coc_data_dir: D:/coc-data
```

### 訓練

```bash
uv sync --extra cu132 --extra onnx --all-groups
uv run --no-sync train experiment=cards
```

第一次執行會把 ResNet18 的 ImageNet 權重下載到 torch 的快取，需要連網一次。合成卡片由 `data.num_workers` 個行程在 CPU 上繪製，訓練速度取決於這一步，所以在 CPU 有餘裕時盡量給多：預設 8 適合多數機器，下方約十分鐘的那次訓練在 24 核 CPU 上用 `data.num_workers=16`。張數與等級用系統字型繪製：Windows 的 Impact、Arial Black、Arial Bold、Segoe UI Black，或多數 Linux 上的 DejaVu Sans Bold，都不存在時改用 Pillow 自帶字型。換成其他字型時，合成卡片會和訓練現有模型時的 Windows 版本略有不同。

在 RTX 5090 上一次訓練約十分鐘，並記錄到 TensorBoard，可用 `uv run --no-sync tensorboard --logdir logs/train/runs` 即時觀看。訓練結束時會以最佳 checkpoint 在真實卡片上測試。該次執行的輸出目錄（`logs/train/runs/<time>/`）會有 checkpoint、`card_report.json`（整體與各單位的 top-1、top-3 準確率，以及混淆清單）與 `card_review.png`，後者列出真實類別機率最低的真實卡片（認錯的排最前）與模型對每張的前三名猜測。

### 評估

對任一 checkpoint 產生同樣的報告與檢視圖：

```bash
uv run --no-sync evaluate data=cards model=cards trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
```

### 匯出

產生 `coc-cards.onnx` 與旁邊的標籤對照 `coc-cards.labels.json`，並檢查 ONNX Runtime 與 PyTorch 在每張真實卡片上的答案一致：

```bash
uv run --no-sync export data=cards model=cards ckpt_path=/path/to/checkpoint.ckpt input_shape=[1,3,176,128] output_path=/path/to/coc-cards.onnx
```

### 使用模型

ONNX 模型的輸入是卡片切圖（在 1600x900 戰鬥畫面上以卡片中心左右各 56 px、y 735 到 888 切下），縮放到 128x176，以 RGB 除以 255 排成 `(batch, 3, 176, 128)`，輸出每一類一個 logit。標籤對照依輸出順序列出每一類的英文與中文名稱、所屬村莊（`world`）、遊戲資料 id 與圖示；取最高 logit 前，只保留畫面上那座村莊的類別。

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

- **資料**：將自訂 `Dataset` 與變動大小標註用的 `collate_fn` 放在 `src/coc_vision/data/components/`，並於 `src/coc_vision/data/` 以 `LightningDataModule` 封裝（包含供 `predict` 使用的 `predict_dataloader`）。

- **模型與匯出**：將純 `nn.Module` backbone 與 head 放在 `src/coc_vision/models/components/`，讓 `export` 可直接追蹤匯出；並於 `src/coc_vision/models/` 的 `LightningModule` 內實作訓練、驗證、`predict_step` 與指標記錄（例如 `torchmetrics` 的 `MeanAveragePrecision`）。

- **設定檔**：在 `configs/data/`、`configs/model/` 與 `configs/experiment/` 新增對應的 YAML 設定檔。

- **選用套件**：視任務需求以 `uv` 安裝額外依賴，例如：

    ```bash
    uv add "torchmetrics[detection]"
    ```

## 貢獻

開發環境、測試、程式碼檢查、文件、CI 與發佈流程請見 [CONTRIBUTING.md](https://github.com/Mai0313/coc-vision/blob/main/.github/CONTRIBUTING.md)。

## 授權與致謝

本專案採用 MIT 授權 — 詳見 [LICENSE](https://github.com/Mai0313/coc-vision/blob/main/LICENSE)。

訓練架構、Hydra 設定佈局與 MNIST 範例改編自 [ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template)（`Copyright (c) 2021 ashleve`）。
