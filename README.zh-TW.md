<div align="center" markdown="1">

# CoC Vision

[![PyPI version](https://img.shields.io/pypi/v/coc-vision.svg)](https://pypi.org/project/coc-vision/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/coc-vision) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/coc-vision/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/coc-vision/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/coc-vision.svg)](https://github.com/Mai0313/coc-vision/graphs/contributors)

</div>

為 [Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 打造的《部落衝突》視覺模型：戰鬥卡片分類器，以及在任何畫面上找出單位圖片與主村莊建築（附等級）的偵測器，以 PyTorch Lightning + Hydra 訓練、以 `uv` 管理。專案由 [Mai0313/lightning-hydra-template](https://github.com/Mai0313/lightning-hydra-template) 建立，保留其 MNIST 範例作為模板的端到端檢查。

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

## 資料格式

模型訓練與測試用的一切都放在同一個資料夾 `data/coc/`，這個倉庫不讀它以外的任何路徑。這個資料夾（見下）加上匯出的模型（ONNX 檔與其標籤檔）就是與遊戲工具之間的全部介面：產生端把資料夾填好，訓練好的模型再以 ONNX 交回去。[Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 是這個格式的一個產生端；任何能寫出相同資料夾與 manifest 的工具都可以。這些資料是遊戲本身的美術與畫面，所以 `data/` 底下的東西絕不提交。

```text
data/coc/
├── art/                    來自遊戲本身的檔案，可重新產生
│   ├── icons/<遊戲版本>/       卡片圖，每個單位一張透明 PNG
│   └── buildings/<遊戲版本>/   每棟建築、城牆、陷阱、障礙物與裝飾在村莊地圖上的圖
├── screens/                真實畫面，未標註
│   ├── scout/day/          其他玩家主村莊的真實畫面
│   └── backgrounds/        空村莊畫面
├── synthetic/              本 repo 畫出的合成畫面，可重新產生
│   └── <名稱>/             一組合成畫面
├── pseudo/<name>/          由 checkpoint 標註的真實畫面，供訓練用
└── exams/                  有標註的真實畫面，無法取代
    ├── battle_cards/       真實戰鬥卡片與其標註
    ├── menus/              測試偵測器用的標註畫面
    └── villages/           測試建築類別用的標註村莊畫面
```

依資料來源分成五組。`art/` 切自遊戲本身的檔案，可以隨時重新產生。`screens/` 是沒人標註過的真實畫面。`exams/` 是有標註的真實畫面，由人工或 agent 標註，無法重新產生，請自行備份。`synthetic/` 放本 repo 用 `art/` 與 `screens/` 畫出的合成畫面組，每組都記下怎麼重畫一次。`pseudo/` 是用訓練好的 checkpoint 標註 `screens/` 裡的畫面，可由兩者重新產生。

`paths.coc_data_dir` 可以整個搬走。每台機器在 `configs/local/default.yaml`（git 會忽略）設定一次，或單次執行傳入：

```yaml
# @package _global_
paths:
  coc_data_dir: D:/coc-data
```

每個 manifest 裡的圖片路徑都相對於該 manifest 所在的資料夾。`world` 是 `day`（主村莊）或 `night`（建築大師基地）。資料設定檔把 `icons_dir` 指向版本資料夾（`art/icons/19.32.4`）；遊戲更新後重新產生資料夾，並改掉該版本。

### `art/icons/<遊戲版本>/`

```text
art/icons/19.32.4/
├── manifest.json
├── overview.png      所有圖示放在同一張總覽圖
├── day/{troops,super_troops,spells,siege_machines,heroes,event}/<Name>.png
└── night/{troops,heroes}/<Name>.png
```

`manifest.json` 含 `game_version` 與 `icons`，每張圖一筆（19.32.4 共 152 筆）：`file`、`world`、`kind`（`troops`、`super_troops`、`spells`、`siege_machines`、`heroes` 或 `event`）、`ability`（英雄技能圖示為 true，與其英雄同一類）、`name`、`en` 與 `zh`（取自遊戲資料表的名稱）、`data_id` 與 `export`（遊戲自己對這張圖的名稱）。類別就是單位，英雄與其技能圖示算同一類，共 144 類。

### `art/buildings/<遊戲版本>/`

```text
art/buildings/19.32.4/
├── manifest.json
├── overview.png      每個類別各一張
└── day|night/<kind>/<Name>/<class_id>__<variant>.png
```

每棟建築在村莊地圖上的樣子，透明 PNG，以遊戲自己的比例繪出（19.32.4 共 4,897 張）。`manifest.json` 含 `game_version`、`tile_units`（地圖一格涵蓋多少個圖片像素：56）與 `images`，每張圖一筆：`file`、`world`、`kind`（`building`、`wall`、`trap`、`obstacle`、`decoration` 或 `ground`，最後一種是村莊的草地與地面，屬於背景）、`name`、`en`、`zh`（遊戲沒有命名時為 null）、`data_id`（同樣可能為 null）、`class_id`、`levels`（外觀相同的第一級與最後一級）、`variant`、`footprint`（`[寬, 高]`，單位是格，`decoration` 與 `ground` 為 null）、`anchor`（`[x, y]`，圖片中其佔地後角所在的像素，見[村莊地圖幾何](#%E6%9D%91%E8%8E%8A%E5%9C%B0%E5%9C%96%E5%B9%BE%E4%BD%95)）與 `export`。

`variant` 為 `base` 表示一般圖。會瞄準的防禦建築有 `turret00` 到 `turret15`（16 個方向），有第二種模式的另有 `alt_base` 與 `alt_turret00` 到 `alt_turret15`；礦與倉庫有 `empty`、`half`、`full`；城牆零件是 `post`、`link1` 到 `link3` 與 `corner*`。[村莊偵測器](#%E6%9D%91%E8%8E%8A%E5%81%B5%E6%B8%AC%E5%99%A8)的合成村莊畫面就是用這個資料夾畫的。

### `exams/battle_cards/`

```text
exams/battle_cards/
├── cards.json   [{card, frame, box, world, centre, ...}]
├── truth.json   {卡片 id: 單位英文名稱}
├── cards/       <卡片 id>.png，卡片切圖（112 x 153）
└── frames/      <frame>.png，卡片所切自的 1600 x 900 戰鬥畫面
```

`box` 是戰鬥畫面像素中的 `[x1, y1, x2, y2]`，`centre` 是卡片的中心 x。這些畫面也當作合成卡片後面的戰場背景，同時是偵測器必須通過的測試。`frames/worlds.tsv` 是選用的，用來指定畫面屬於哪座村莊（不含副檔名的檔名、一個 tab、`day` 或 `night`）；沒列出的畫面視為 `day`。

### `screens/scout/day/`

未標註的 1600 x 900 PNG，每個檔案是一個對手的主村莊畫面。偵測器的合成畫面借用其戰場區域。

### `exams/menus/`

```text
exams/menus/
├── labels.json   {"screens": [{file, screen, world, boxes: [{box, unit, style}]}]}
└── frames/       這些畫面
```

`screen` 是畫面種類（`army`、`donate` 等），`box` 是像素中的 `[x1, y1, x2, y2]`，`unit` 是單位英文名稱，不計入成績的框為 null，`style` 是圖片的畫法。

### `exams/villages/`

版面與 `exams/menus/` 相同，是不同村莊的真實主村莊戰鬥或偵查畫面，每棟建築都框起來。`unit` 放建築在 buildings manifest 裡的 `class_id`（如 `Cannon_13`），藏得太深而不值得要求偵測器找到的建築為 null；`screen` 是 `village`，`style` 是佔地（`2x2`、`3x3` 或 `4x4`）。框涵蓋建築圖片露出的部分，被 HUD 或卡片列遮住的地方會被切掉。城牆、陷阱、障礙物與裝飾不框。

### `screens/backgrounds/`

空的主村莊整張 1600 x 900 PNG 畫面：沒有建築，沒有軍隊。`empty-base-edit-as-left.png` 是畫著格線的佈局編輯畫面，下方的 26.0 px 格寬就是在這張上量的；村莊偵測器把它的地面（按鈕之間、托盤之上的部分）墊在部分合成村莊底下，這裡沒有其他檔案會被讀取。

### `synthetic/<名稱>/`

```text
synthetic/<名稱>/
├── set.json      這組是怎麼畫的
├── labels.json   每張畫面的框，格式同 exams/*/labels.json
├── hud.png       蓋在主村莊戰鬥畫面上的 HUD
└── frames/       <index>.jpg，1024 x 576
```

由 `synthesize` 一次寫出的一組合成畫面，種類與比例和[村莊偵測器](#%E6%9D%91%E8%8E%8A%E5%81%B5%E6%B8%AC%E5%99%A8)訓練時即時畫的一樣：村莊建築都框起來並帶卡片列的主村莊戰鬥畫面、選單畫面、建築大師基地畫面，建築涵蓋每個等級。畫面是乾淨的，尺寸就是網路的輸入大小，JPEG 品質為 `quality`（預設 92）：訓練時加的模糊、雜訊與壓縮不在裡面。

`labels.json` 和 `exams/*/labels.json` 一樣列出 `screens`：`frames/` 下的 `file`、`screen`（`battle` 或 `menu`）、`world` 與 `boxes`，另外每張畫面帶 `index`。每個框有 `box`（畫面的像素座標）、`unit`（單位的英文名或建築的 `class_id`；藏得太深而不值得要求偵測器找到的建築為 null）、`key`（label map 裡該類別的 key，同樣情況為 null）與 `style`（單位圖片為 `battle` 或 `tile`，建築為佔地，null 框為 `building`）。

`set.json` 記錄 `seed`、`count`、`image_size`、`quality`、畫這組用的資料設定（路徑相對於 `data/coc/`）、切 HUD 用的畫面、依序排列的類別 key 與 commit。第 `i` 張只由 seed 與 `i` 決定，HUD 只切一次並存成 `hud.png`，所以中斷的執行會從中斷處接著畫，`count` 調大會補上缺的畫面，同一個 commit 與設定會畫出同一組；用不同設定寫進同一個資料夾會被拒絕。

```bash
uv run --no-sync synthesize name=village-a count=2000             # 6 個 worker 行程，優先權低於一般
uv run --no-sync synthesize name=village-a count=20000 workers=12  # 補上缺的畫面
```

### `pseudo/<name>/`

```text
pseudo/<name>/
├── pseudo.json   標註時用的 checkpoint、門檻、區域與畫面 glob
├── train/        labels.json 與 frames/，格式同 exams/villages/
└── val/          同上，用來選 checkpoint
```

由 `pseudo_label` 用偵測器 checkpoint 標註的真實主村莊畫面。最終分數達到 `keep_score`（0.7）的建築偵測成為帶 `class_id` 與 `key` 的框；其他最終分數或中心分數達到 `ignore_score`（0.3）的偵測（單位圖也算）成為 `unit` 與 `key` 為 null、`style` 為 `ignore` 的框，`ignore_regions` 的每一塊也是（預設是卡片列 `[0, 728, 1600, 900]`，每張偵察畫面上都顯示偵察者自己的軍隊）。每個框也帶著偵測的 `score`。依 `seed` 抽出 `val_count` 張（50）放進 `val/`，其餘放進 `train/`，從讀取處建立硬連結。同時存在於 `exams/` 底下的畫面（依檔名或內容）會被拒絕，已存在的資料夾也會。

```bash
uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=scout-v1 'frames=${paths.coc_data_dir}/screens/scout/day/*.png'
```

### 資料從哪來

| 資料夾                                                   | 產生方式                                                            | 需要                                                                                                                  |
| -------------------------------------------------------- | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `art/icons/`                                             | `ai_coc dataset icons --dir data/coc/art/icons`                     | Windows、已開啟並裝好遊戲的 MuMu Player 12 或 LDPlayer 14（它從模擬器上讀遊戲自己的檔案）；不碰畫面，不花資源         |
| `art/buildings/`                                         | `ai_coc dataset buildings --dir data/coc/art/buildings`             | 同上；需要幾分鐘                                                                                                      |
| `screens/scout/day/`                                     | `ai_coc dataset scout --dir data/coc/screens/scout/day --count 100` | 同上，遊戲須為 1600x900，而且它會操作遊戲：一個對手接一個對手搜尋，每次搜尋都花金幣（`--keep-gold` 設定停下來的底線） |
| `exams/battle_cards/`、`exams/menus/`、`exams/villages/` | 人工或 agent 標註                                                   | 無法重新產生                                                                                                          |
| `screens/backgrounds/`                                   | 空村莊的截圖，手動保存                                              | 無法重新產生                                                                                                          |
| `synthetic/<名稱>/`                                      | `uv run --no-sync synthesize name=<名稱> count=<n>`                 | `art/` 與 `screens/`；可依 `set.json` 重畫                                                                            |
| `pseudo/<name>/`                                         | `uv run --no-sync pseudo_label ckpt_path=<ckpt> name=<name>`        | 訓練好的村莊偵測器 checkpoint 與 `screens/scout/day/`                                                                 |

`icons` 與 `buildings` 會在 `--dir` 裡建一個以遊戲版本命名的資料夾，同一版本再跑一次會整個換掉。遊戲更新後兩個都重跑一次；`scout` 與 `exams/` 不受影響。`exams/` 無法重新產生，請自行備份，手動保存的 `screens/backgrounds/` 也一樣；`art/` 可以重新產生。

## 村莊地圖幾何

把建築畫到村莊畫面上要用的數據，每一項都註明在哪裡量的。畫面都是 1600 x 900。

- **格線。** 地圖的兩個方向斜率為 0.75（`y = ±0.75x`），所以一格是寬度兩倍於高度的菱形。量法：在空的佈局編輯畫面上擬合格線，斜率從 0.70 掃到 0.80 在 0.75 達到峰值；再到真實戰鬥畫面上，沿紅色部署線掃描，同樣沒有偏離 0.75。
- **格子大小。** 在佈局編輯畫面上一格寬 26.0 px，把擬合出的線畫上去之後經目視確認完全吻合。在真實戰鬥畫面上一格寬 25.5 到 27.9 px：每場戰鬥的縮放不同，所以格線必須逐張畫面擬合，沒有固定的週期或原點。一格的高是寬的 0.75 倍。
- **地圖大小。** 地圖是 50 x 50 格。可建造的方形是第 3 線到第 47 線之間的 44 格，在真實戰鬥畫面上量得：預設場景中平滑的棋盤格草地剛好從第 3 線開始、到第 47 線結束，外側 3 格寬的帶狀區是粗糙的草，棋盤格類場景顯示的也是同樣的 44 格。
- **紅色部署線。** 紅線沿著格子邊緣走，絕不超出第 2 線與第 48 線之外：建築保留一格不可部署的邊距，所以蓋到 44 格方形邊緣的村莊，其最外側的紅線落在第 2 線與第 48 線上。在 90 張真實戰鬥畫面上量得：紅色筆畫的直線像素落在擬合線 1.5 px 以內（中位數 91%）。
- **錨點。** 建築圖的 `anchor` 是其佔地的後（上）角，水平置中。證據：2 x 2、3 x 3、4 x 4 佔地的底座圖案中心分別位於錨點下方 1、1.5、2 格，而在真實偵察畫面上，4 x 4 大本營圖片的底部剛好對上其佔地的前角。
- **繪製比例。** `每格像素 ÷ tile_units`，`tile_units` 取自 buildings 的 manifest（56）。每格 26.0 px 時約為 0.46；在真實偵察畫面上擬合出的精靈比例是 0.465。
- **建築擺放。** 佔地有 1 x 1（城牆、小陷阱）、2 x 2、3 x 3 與 4 x 4 格。依佔地前角由後往前繪製，並放在 44 格方形之內。
- **尚未量測。** 建築大師基地的鏡頭與地圖大小，以及少數精靈（攻城工坊 1 級、炸彈塔 13 級）在遊戲裡是否同樣偏離其佔地中心至多半格。

## 戰鬥卡片分類器

模型辨識一張戰鬥卡片是哪個單位，涵蓋兩座村莊：每個單位一類（遊戲版本 19.32.4 共 144 類），英雄與其技能圖示算同一類。訓練只用由單位圖示畫出的合成卡片，測試則用從真實戰鬥畫面切下、人工標註的卡片。這些資料是遊戲本身的美術，只留在自己的機器上，絕不進入此倉庫；checkpoint、匯出的模型與由它們畫出的檢視圖也一樣。

### 資料

訓練讀取 `art/icons/`（合成卡片）與 `exams/battle_cards/`（真實卡片：測試集，以及合成卡片後面的戰場背景），見[資料格式](#%E8%B3%87%E6%96%99%E6%A0%BC%E5%BC%8F)。訓練只需要 `art/icons/`；沒有 `exams/battle_cards/` 時改用合成卡片測試，沒有 `exams/battle_cards/frames/` 時合成背景改為雜訊。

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

## 單位圖示偵測器

偵測器的輸入是整張畫面，輸出畫面上每個單位圖片的框，各附單位（與分類器相同的類別與標籤對照）與分數，不論遊戲把圖片畫在哪裡、畫多大：戰鬥卡片列、軍隊編輯的卡片與小圖、已儲存的軍隊、增援視窗、聊天請求。不必先把圖片切出來。它是單階段、無 anchor 的網路：ResNet18 特徵金字塔在 8 x 8 px 的格子上預測每一格是圖片中心的可能性、圍住它的框與單位。

訓練只用合成畫面。十張裡有六張是戰鬥畫面，依遊戲的排法放一列 1 到 14 張合成卡片（卡片間距 120 到 127 px，部隊、援軍部隊、攻城機器、英雄、法術之間留較寬的間隔，卡片列捲動超出畫面邊緣時卡片被切掉，最後一張後面有空格）。其餘是選單：視窗與面板上排著格狀或互相重疊成列的單位小圖，寬 44 到 200 px，帶著那些畫面會加的標記（數量、等級徽章、資訊按鈕、人口或費用欄），有些變灰或半透明，旁邊還有不含單位的誘餌小圖與小徽章，代替英雄裝備與寵物，一律不框。兩種畫面的背景戰場都取自 `screens/scout/day/`。

測試用訓練從不使用的真實畫面：`exams/battle_cards/frames/` 裡 77 張標註好的戰鬥畫面，是必須持續通過的門檻；以及 `exams/menus/` 裡的畫面，每個框都標記其圖片樣式，所以報告會分樣式各自計分。

```text
data/coc/exams/menus/
├── labels.json   每張畫面：檔案、畫面種類、村莊，以及各個框（像素座標、單位英文名稱，或不計分的框為 null、樣式）
└── frames/       這些畫面
```

### 訓練

```bash
uv run --no-sync train experiment=unit_icons data.num_workers=24
```

訓練速度同樣取決於畫面的繪製，所以在 CPU 有餘裕時盡量多給載入行程。訓練結束時會以最佳 checkpoint 在真實畫面上測試，該次執行的輸出目錄會有 `detect_report.json` 與 `detect_review.png`。報告包含 IoU 0.5 的 mAP；找到且單位正確、找到但單位錯誤、漏掉的圖片數；沒有單位圖片卻框出的數量；依畫面種類的同樣數字，以及依圖片樣式的正確、錯誤、漏掉數；各單位的計數；以及每個錯誤所在的畫面與框。檢視圖把錯誤最多的畫面排最前，裁到其框的範圍並畫出每個框：綠色正確，紅色單位錯誤（附正確單位），橘色該處沒有單位，藍色碰到畫面左右邊緣而該處沒有標註的框（標註不含被畫面切掉的卡片，所以另計而不算錯誤），洋紅色漏掉的圖片。

### 評估與推論

```bash
uv run --no-sync evaluate data=unit_icons model=detect trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict data=unit_icons model=detect trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
```

`predict` 讀取 `data.predict_dir` 裡的每張 PNG、JPEG 或 WebP 畫面（省略時讀標註好的戰鬥畫面），把每張畫上框與單位名稱後寫到該次執行輸出目錄的 `predictions/` 下，並把所有框寫成 `detections.json`：每張畫面的名稱、村莊、尺寸與偵測結果（畫面像素座標的框、類別索引、key、英文名稱與分數），由強到弱排列。畫面的村莊取自畫面旁的 `worlds.tsv`（不含副檔名的檔名、一個 tab、`day` 或 `night`）；沒列出的畫面當作 `data.default_world`，未設定時為 `day`。

### 匯出

產生 `coc-unit-icons.onnx` 與其標籤對照，並檢查 ONNX Runtime 與 PyTorch 在每張真實畫面上一致：

```bash
uv run --no-sync export data=unit_icons model=detect ckpt_path=/path/to/checkpoint.ckpt input_shape=[1,3,576,1024] output_names=[boxes,scores,class_logits] output_path=/path/to/coc-unit-icons.onnx
```

### 使用偵測器

- **輸入**：整張畫面縮放到 1024x576（雙線性，與 Pillow 的 `resize` 相同），以 RGB 除以 255 排成 `(batch, 3, 576, 1024)` 的 float32 張量。其他長寬比的畫面直接拉伸到這個尺寸。
- **輸出**：`boxes` `(batch, 100, 4)`，`x1, y1, x2, y2` 以畫面寬高的比例表示；`scores` `(batch, 100)`，網路認為該處是單位圖片中心的把握，由強到弱；`class_logits` `(batch, 100, 144)`，順序同標籤對照。最後一個偵測之後的列全為零。
- **解碼**：去掉分數為 0 的列；把 `world` 不是畫面上那座村莊的類別 logit 設為負無限大，取 softmax，保留最佳類別與其機率 `p`；偵測的最終分數是 `score x p`，低於 0.7 的不是單位圖片。不需要 NMS：網路只保留分數高於周圍八格的格子，並丟掉與更強的框重疊超過一半（IoU 0.5）的框，所以一張圖片只會產生一列。框乘以畫面寬高即為像素座標。

標籤對照的 `input` 與 `output` 區段也記載這些數字。

## 村莊偵測器

同一個網路也找出主村莊的建築，並附上等級：buildings manifest 裡每一種外觀一個類別（所有 `kind: building`、`world: day` 的 `class_id`，遊戲版本 19.32.4 共 487 個），涵蓋其 `levels` 內的等級，排在 144 個單位類別之後。城牆、陷阱、障礙物、裝飾與建築大師基地的建築不是類別。

沒有任何來源提供真實畫面上建築的位置，所以只用合成畫面訓練，由[村莊地圖幾何](#%E6%9D%91%E8%8E%8A%E5%9C%B0%E5%9C%96%E5%B9%BE%E4%BD%95)用 `art/buildings/` 的圖畫出：

- **村莊。** manifest 的 `ground` 圖片（偶爾也用 `screens/backgrounds/` 裡佈局編輯畫面的地面），調整色調來代表其他場景，每格隨機 24 到 30 px，地圖中心落在畫面中心附近的任意位置。每個基地有一個等級，各種建築的數量大約和真實基地一樣（一座大本營、最多六座金礦、很少出現隱形電磁塔，因為偵查時看不到），每棟都取該種建築裡最接近這個等級的類別，有些基地則不分等級；城牆也跟著這個等級。四個基地裡有三個照玩家的蓋法擠在一起：一個大小剛好以真實基地的密度裝下所有建築的方格，四周與中間有城牆，建築放在裡面，墓碑散在建築之間，擠不進去的放到城牆外。其餘的建築散在 44 格見方內或往中間擠，配上成段與成圈的城牆。樣式隨機（砲塔方向、填充程度、另一種模式），有的建築底下墊一塊較暗的佔地色塊，障礙物多半落在外圍一圈，裝飾到處都有，一律不框。沒有陷阱：對手的陷阱是看不見的。建築周圍一格內戰鬥時不能下兵的地面會變暗，常常是一格一格的棋盤紋，外面圍一條細紅線；部落城堡上方多半有部落徽章（帶等級）和大字描邊的部落名稱。
- **畫面。** 主村莊戰鬥畫面把每張真實戰鬥與偵查畫面共有的 HUD 蓋在村莊上，這個 HUD 是從 `screens/scout/day/` 與 `exams/battle_cards/frames/` 的真實主村莊畫面中最多 48 張切出來的（各畫面之間不變的部分；建築測試畫面不用），寫上隨機名稱與戰利品，並像單位偵測器一樣加上卡片列。被 HUD 或卡片列遮住的建築，依露出的部分框起來，大半被遮住的建築是不計入成績的框。選單與建築大師基地畫面站在沒有建築的村莊上，所以沒有任何未框的建築會進到網路；不再有真實畫面借出戰場，`screens/scout/day/` 空出來可以拿來測試。

測試仍用單位測試畫面，每張畫面只對單位圖片計分；也用 `exams/villages/`，只對建築計分：報告多一個 `building_types`，計數相同，但每個類別換成其建築，所以等級找錯的建築在這裡算對，在主要計數裡算錯。`styles` 給每種佔地大小各自的計數。

```bash
uv run --no-sync train experiment=village
uv run --no-sync evaluate data=village model=detect_village trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict data=village model=detect_village trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
uv run --no-sync export data=village model=detect_village ckpt_path=/path/to/checkpoint.ckpt input_shape=[1,3,576,1024] output_names=[boxes,scores,class_logits] output_path=/path/to/coc-village.onnx
```

`experiment=village_v2a` 與 `experiment=village_v2b` 只從檔案訓練，不畫任何畫面：從每次執行在 `model.init_weights` 指定的 checkpoint 權重開始（`null` 則只從 ImageNet backbone 開始），照原樣讀取 `data.synthetic_dirs` 裡的合成集，並依 `pseudo/scout-v1/val/` 上只算建築的 `val/right`（其標註建築在分數門檻下被找對的比例）保留 checkpoint。`village_v2b` 另外讓 `pseudo/scout-v1/train/` 佔每個 batch 的 `real_share`（0.3），兩者沒有其他差別。沒有類別的框在那裡什麼都不教，既不教有建築也不教沒有。訓練畫面在載入時加上劣化與色彩抖動，真實畫面另外隨機放大最多 `real_zoom`（1.25）倍；6 個 loader worker 以低於一般的優先權執行。不讀 `exams/` 底下的任何資料夾，兩者也都不跑測試步驟：exams 照上面用 `evaluate` 評分。

```bash
uv run --no-sync train experiment=village_v2a 'data.synthetic_dirs=[${paths.coc_data_dir}/synthetic/<name>]' model.init_weights=/path/to/checkpoint.ckpt
uv run --no-sync train experiment=village_v2b 'data.synthetic_dirs=[${paths.coc_data_dir}/synthetic/<name>]' model.init_weights=/path/to/checkpoint.ckpt
```

輸入與解碼都和單位偵測器相同，只是每張輸出 300 列而不是 100 列（一座滿的基地有遠超過 100 棟建築），每列 631 個 logit。標籤對照先列單位再列建築：建築的項目有 `kind: building`、其 `class_id`、`levels` 與 `footprint`。每個建築類別都是 `day` 類別，所以在建築大師基地畫面上沒有任何一個能勝出。

### 從資料到驗證過的模型

整條流程只需要這個 repo 與 `data/coc/`。每一步只讀 `data/coc/` 與傳給它的 checkpoint 路徑，執行結果寫在 `logs/<task>/runs/<日期>_<時間>/`（`paths.log_dir`）。

1. **準備 `data/coc/`。** 它被 git 忽略，每台機器自行放入：`art/icons/<遊戲版本>/`、`art/buildings/<遊戲版本>/` 與 `screens/scout/day/` 來自 `ai_coc dataset icons`、`ai_coc dataset buildings` 與 `ai_coc dataset scout`（見[資料從哪來](#%E8%B3%87%E6%96%99%E5%BE%9E%E5%93%AA%E4%BE%86)）；`exams/` 與 `screens/backgrounds/` 是手動保存的，無法重新產生。放在別處時把 `paths.coc_data_dir` 指過去。

2. **安裝** GPU 與 ONNX extras：

    ```bash
    uv sync --extra cu132 --extra onnx --all-groups
    ```

3. **畫一組合成集**到 `synthetic/<名稱>/`：

    ```bash
    uv run --no-sync synthesize name=village-a count=20000
    ```

4. **用 checkpoint 標註真實畫面**到 `pseudo/<名稱>/train/` 與 `pseudo/<名稱>/val/`：最終分數 0.7 以上的建築偵測成為標註；其他最終分數或中心分數 0.3 以上的偵測，以及卡片列 `[0, 728, 1600, 900]`，成為不計分的框；同時是 exam 的畫面會被拒絕。第一個 checkpoint 來自訓練時邊畫畫面的 `train experiment=village`。

    ```bash
    uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=scout-v1 'frames=${paths.coc_data_dir}/screens/scout/day/*.png'
    ```

5. **訓練** `village_v2a`（只有合成畫面）或 `village_v2b`（再加上標註過的真實畫面）。兩者都跑完 8 個 epoch，寫出 `checkpoints/epoch_<n>.ckpt`（在 `pseudo/scout-v1/val/` 上 `val/right` 最好的 epoch）與 `checkpoints/last.ckpt`。驗證標註就是標註用 checkpoint 自己有把握的偵測，所以那個 checkpoint 在 `val/right` 上約為 1.0，它漏掉的建築在那裡不算分，只有 exams 看得到：

    ```bash
    uv run --no-sync train experiment=village_v2b 'data.synthetic_dirs=[${paths.coc_data_dir}/synthetic/village-a]' model.init_weights=/path/to/checkpoint.ckpt
    ```

6. **為 exams 評分**（`exams/battle_cards/`、`exams/menus/`、`exams/villages/`），前面任何一步都不讀它們。執行會寫出 `detect_report.json`（在 `model.score_threshold`（0.7）下的計數，分類別、分佔地大小、也分建築種類）與 `detect_review.png`；加上 `model.score_threshold=0.3` 則改在 0.3 計數：

    ```bash
    uv run --no-sync evaluate data=village model=detect_village trainer=gpu ckpt_path=/path/to/checkpoints/epoch_005.ckpt
    ```

7. **匯出** ONNX，標籤對照寫在旁邊的 `<名稱>.labels.json`：

    ```bash
    uv run --no-sync export data=village model=detect_village ckpt_path=/path/to/checkpoints/epoch_005.ckpt input_shape=[1,3,576,1024] output_names=[boxes,scores,class_logits] output_path=/path/to/coc-village.onnx
    ```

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
