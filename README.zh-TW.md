<div align="center" markdown="1">

# CoC Vision

[![PyPI version](https://img.shields.io/pypi/v/coc-vision.svg)](https://pypi.org/project/coc-vision/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/coc-vision) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/coc-vision/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/coc-vision/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/coc-vision.svg)](https://github.com/Mai0313/coc-vision/graphs/contributors)

</div>

為 [Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 打造的《部落衝突》視覺模型：同時辨識單位圖片、主村莊建築、頂端氣泡與建築大師基地建築（附等級）的雙世界偵測器，以及場地分割模型，以 PyTorch Lightning + Hydra 訓練、以 `uv` 管理。專案由 [Mai0313/lightning-hydra-template](https://github.com/Mai0313/lightning-hydra-template) 建立，保留其 MNIST 範例作為模板的端到端檢查。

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

模型訓練與測試用的一切都放在同一個資料夾 `data/coc/`，這個倉庫不讀它以外的任何路徑。這個資料夾（見下）加上匯出的模型（ONNX 檔與其標籤檔）就是與遊戲工具之間的全部介面：產生端把資料夾填好，訓練好的模型再以 ONNX 交回去。[Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 是這個格式的一個產生端；任何寫出同樣資料夾與 manifest 的東西都行。這些資料是遊戲本身的美術與畫面，所以 `data/` 底下的任何東西都不會被提交。

```text
data/coc/
├── raw/                                     遊戲給的原始資料，不編輯
│   ├── art/
│   │   ├── icons/<遊戲版本>/                卡片圖，每個單位一張透明 PNG
│   │   ├── buildings/<遊戲版本>/            每棟建築、城牆、陷阱、障礙物與裝飾在村莊地圖上的圖
│   │   └── bubbles/<遊戲版本>/              頂端採集器、升級、通知與對話框氣泡圖示
│   ├── screens/<YYYYMMDD>_<來源>_<內容>/    一批真實畫面，未標註
│   ├── lattice/*.json                         真實畫面的選用晶格擬合結果
│   └── backgrounds/                         空村莊畫面
├── synthetic/<YYYYMMDD>_<名稱>_<數量>/      一組合成畫面，由本 repo 畫出
├── labels/<YYYYMMDD>_<來源>_<標註者>/       raw 畫面的標註，以及訓練與驗證清單
└── eval/                                    測試集，凍結不動
    ├── battle_cards/                        真實戰鬥卡片與其標註
    ├── field/                               場地分割用的已標註真實主村莊畫面
    ├── menus/                               測試偵測器用的標註畫面
    └── villages/                            測試建築類別用的標註村莊畫面
```

依資料的命運分成四個資料夾。`raw/` 是遊戲給的原始資料：美術切自遊戲本身的檔案，可以重新產生；畫面無法重新取得，請自行備份。`synthetic/` 放本 repo 用 `raw/` 畫出的合成畫面組，每組都記下怎麼重畫一次，所以可以重畫。`labels/` 放用訓練好的 checkpoint 對 `raw/screens/` 做的標註，以及把它們分成訓練與驗證畫面的清單，不複製任何圖片。`eval/` 是測試集：有標註的真實畫面，由人工或 agent 標註。它從不用來訓練或選 checkpoint，無法重新產生，只在明確決定時才會變動，請自行備份。

`raw/screens/`、`synthetic/` 與 `labels/` 底下的資料夾命名為 `<YYYYMMDD>_<來源>_<內容>`：建立的日期、從哪來（`scout`、`village`）、內容是什麼（`farming`、`armies`、`pseudo-v1`、`20k`）。資料集版本一旦指名某個資料夾，裡面就不再變動：新資料是新資料夾加一個新的資料集檔案（見[資料集版本](#%E8%B3%87%E6%96%99%E9%9B%86%E7%89%88%E6%9C%AC)）。

`paths.coc_data_dir` 可以整個搬走。每台機器在 `configs/local/default.yaml`（git 會忽略）設定一次，或單次執行傳入：

```yaml
# @package _global_
paths:
  coc_data_dir: D:/coc-data
```

每個 manifest 裡的圖片路徑都相對於該 manifest 所在的資料夾。`world` 是 `day`（主村莊）或 `night`（建築大師基地）。資料設定檔把 `icons_dir` 指向版本資料夾（`raw/art/icons/19.32.4`）；遊戲更新後重新產生資料夾，並改掉該版本。

### `raw/art/icons/<遊戲版本>/`

```text
raw/art/icons/19.32.4/
├── manifest.json
├── overview.png      所有圖示拼在一張圖上
├── day/{troops,super_troops,spells,siege_machines,heroes,event}/<Name>.png
└── night/{troops,heroes}/<Name>.png
```

`manifest.json` 有 `game_version` 與 `icons`，每張圖一筆（19.32.4 共 152 筆）：`file`、`world`、`kind`（`troops`、`super_troops`、`spells`、`siege_machines`、`heroes` 或 `event`）、`ability`（英雄的技能圖示為 true，與其英雄共用一個類別）、`name`、`en` 與 `zh`（遊戲資料表裡的名稱）、`data_id` 與 `export`（遊戲自己給這張圖的名稱）。類別就是單位，英雄與其技能圖示算一個：共 144 個。

### `raw/art/buildings/<遊戲版本>/`

```text
raw/art/buildings/19.32.4/
├── manifest.json
├── overview.png      每個類別一張圖
└── day|night/<kind>/<Name>/<class_id>__<variant>.png
```

每棟建築在村莊地圖上畫出的透明 PNG，採遊戲自己的比例（19.32.4 共 4,897 張）。`manifest.json` 有 `game_version`、`tile_units`（一格地圖佔多少圖片像素：56）與 `images`，每張圖一筆：`file`、`world`、`kind`（`building`、`wall`、`trap`、`obstacle`、`decoration` 或 `ground`，最後一種是村莊的草地與地板，屬於背景）、`name`、`en`、`zh`（遊戲沒命名時為 null）、`data_id`（同樣可為 null）、`class_id`、`levels`（外觀相同的第一與最後等級）、`variant`、`footprint`（以格數計的 `[寬, 高]`，`decoration` 與 `ground` 為 null）、`anchor`（`[x, y]`，圖片中其佔地後方角落所在的像素；見[村莊地圖幾何](#%E6%9D%91%E8%8E%8A%E5%9C%B0%E5%9C%96%E5%B9%BE%E4%BD%95)）與 `export`。

`variant` 為 `base` 表示一般圖片。會瞄準的防禦建築有 `turret00` 到 `turret15`（16 個方向），有第二種模式的另有 `alt_base` 與 `alt_turret00` 到 `alt_turret15`；礦場與儲存器有 `empty`、`half` 與 `full`；城牆件為 `post`、`link1` 到 `link3` 與 `corner*`。[村莊偵測器](#%E6%9D%91%E8%8E%8A%E5%81%B5%E6%B8%AC%E5%99%A8)的合成村莊畫面就是用這個資料夾畫的。

### `raw/art/bubbles/<遊戲版本>/`

從遊戲 UI 圖集切出的頂端氣泡與遮擋精靈（19.32.4 版 `manifest.json` 共 48 張：28 個可訓練 `bubble` 類別涵蓋資源採集器、儲金/水庫、部落寶庫、建築工人/實驗室狀態、商人、船隻與通知圖示，外加 20 個不計分 `event` / `bar` / `text_bubble` 遮擋覆蓋層）。`village_v6` 合圖時會將這些氣泡附著到對應建築、船隻錨點或隨機地面雜物上，並施加縮放與螢幕抖動。

### `raw/screens/<YYYYMMDD>_<來源>_<內容>/`

對手主村莊的未標註 1600 x 900 PNG 畫面，一個檔案一張，每批 `ai_coc dataset scout` 蒐集的畫面一個資料夾。偵測器的合成畫面從這些資料夾借戰場與 HUD，`pseudo_label` 也標註它們。資料夾裡可以放一份記錄偵查時帶的軍隊的檔案：

- `army.json`：整批都是同一支軍隊，`{"units": {名稱: 數量}, "siege": 名稱, "spells": {名稱: 數量}}`，用遊戲的英文名稱。
- `armies.json`：整批輪流用好幾支軍隊，`{"heroes": [名稱], "armies": {"a1": {units, siege, spells}, ...}}`，軍隊標籤 `a1` 到 `a9` 就是每個檔名裡 `pseudo2-` 後面的那一段。

目前的資料夾：

| 資料夾                   | 畫面數 | 內容                                                                                                                                       |
| ------------------------ | ------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `20261129_scout_tests`   | 18     | 最初的偵查測試（`scout-check`、`scout-floor`、`scout-move-check`、`leave-check`）                                                          |
| `20261130_scout_farming` | 500    | 農場軍隊（Dragons Squad 3、Balloon Squad 6、Archer 1、Sky Wagon、Rage Spell 4、Freeze Spell 3），由 `labels/20261201_scout_pseudo-v1` 標註 |
| `20261201_scout_farming` | 164    | 同一支農場軍隊                                                                                                                             |
| `20261201_scout_armies`  | 1,337  | 九支軍隊 `a1` 到 `a9`，每支都帶四位英雄                                                                                                    |

### `raw/backgrounds/`

空主村莊的整張 1600 x 900 PNG 畫面：沒有建築、沒有軍隊。`empty-base-edit-as-left.png` 是畫著格線的佈局編輯器，也是下面 26.0 px 格寬的量測畫面；村莊偵測器把它的地板（編輯器按鈕之間、托盤上方）鋪在部分合成村莊底下，這裡的其他檔案都不讀。

### `eval/battle_cards/`

```text
eval/battle_cards/
├── cards.json   [{card, frame, box, world, centre, ...}]
├── truth.json   {卡片 id: 單位的英文名稱}
├── cards/       <卡片 id>.png，卡片裁切圖（112 x 153）
└── frames/      <frame>.png，卡片所取自的 1600 x 900 戰鬥畫面
```

`box` 是戰鬥畫面像素中的 `[x1, y1, x2, y2]`，`centre` 是卡片中心的 x。這些畫面是偵測器必須通過的測試。選用的 `frames/worlds.tsv` 指定畫面的村莊（不含副檔名的檔名、一個 tab、`day` 或 `night`）；沒列出的畫面視為 `day`。

### `eval/menus/`

```text
eval/menus/
├── labels.json   {"screens": [{file, screen, world, boxes: [{box, unit, style}]}]}
└── frames/       畫面
```

`screen` 是畫面種類（`army`、`donate` 等），`box` 是像素中的 `[x1, y1, x2, y2]`，`unit` 是單位的英文名稱，或 null 表示不計分的框，`style` 是圖片的畫法。

### `eval/villages/`

與 `eval/menus/` 相同的格式，用於不同村莊的真實主村莊戰鬥或偵查畫面，每棟建築都框起來。`unit` 放建築在建築 manifest 裡的 `class_id`（如 `Cannon_13`），或 null 表示被遮得太多、不對偵測器計分的建築；`screen` 是 `village`，`style` 是佔地大小（`2x2`、`3x3` 或 `4x4`）。框涵蓋建築圖片露出的部分，被 HUD 或卡片列遮住處會被裁掉。城牆、陷阱、障礙物與裝飾不框。

### `eval/night/`

```text
data/coc/raw/night/20261212/openings.tsv    file (relative to data/coc), stage (1 or 2), sha256
data/coc/raw/screens/<batch>/worlds.tsv    <stem>    night
```

```bash
uv run --no-sync python -m scripts.prepare_night_split
```

```text
data/coc/labels/20261212_night_split/train.txt    272 + 255
data/coc/labels/20261212_night_split/val.txt       26 + 24
data/coc/eval/night/frames/                       56 + 48
```

已覆核的第一、二階段夜世界開局（`eval/night/`）與自家時光鐘塔樣本（`eval/night_own/`）可透過 `uv run --no-sync python -m scripts.prepare_night_benchmark` 合併至 `eval/night_benchmark/`，供 `evaluate` 搭配 `data.building_exams_dir=data/coc/eval/night_benchmark` 計分。

### `synthetic/<YYYYMMDD>_<名稱>_<數量>/`

```text
synthetic/20261201_village_20k/
├── set.json      這一組怎麼畫的
├── labels.json   每張畫面的框，格式同 eval/*/labels.json
├── hud.png       蓋在日間戰鬥畫面上的 HUD
└── frames/       <index>.jpg，1024 x 576
```

由 `synthesize` 一次寫出的一組合成畫面，種類與比例與[村莊偵測器](#%E6%9D%91%E8%8E%8A%E5%81%B5%E6%B8%AC%E5%99%A8)訓練時即時畫的一致：框好建築的村莊上疊卡片列的日間戰鬥畫面、選單畫面與建築大師基地畫面，各等級的建築都有。畫面乾淨、為網路的輸入大小、以 `quality`（預設 92）存成 JPEG：訓練會加上的模糊、雜訊與壓縮不在裡面。

`labels.json` 的 `screens` 與 `eval/*/labels.json` 一樣：`file` 在 `frames/` 底下、`screen`（`battle` 或 `menu`）、`world` 與 `boxes`，另加每張畫面的 `index`。框有畫面像素中的 `box`、`unit`（單位的英文名稱或建築的 `class_id`，被遮得太多、不對偵測器計分的建築為 null）、`key`（類別在標籤檔裡的 key，同樣可為 null）與 `style`（單位圖片為 `battle` 或 `tile`，建築為佔地大小，null 的框為 `building`）。

`set.json` 記下 `seed`、`count`、`image_size`、`quality`、畫這組時用的資料設定（路徑相對於 `data/coc/`，維持畫的當時的樣子）、HUD 切自哪些畫面、依序的類別 key 與 commit。第 `i` 張畫面只由 seed 與 `i` 畫出，HUD 只切一次存成 `hud.png`，所以中斷的執行會從停下處接續，較大的 `count` 會補畫缺的畫面，同樣的 commit 與設定畫出同樣的一組；用其他設定寫進同一個資料夾會被拒絕。

```bash
uv run --no-sync synthesize name=20261201_village_2k count=2000              # 6 個低於一般優先權的 worker 行程
uv run --no-sync synthesize name=20261201_village_20k count=20000 workers=12  # 12 個 worker；在中斷的組上再跑一次會接續
```

### `labels/<YYYYMMDD>_<來源>_<標註者>/`

```text
labels/20261201_scout_pseudo-v1/
├── pseudo.json   標註時用的 checkpoint、門檻、區域與畫面 glob
├── labels.json   {"screens": [...]}，所有標註過的畫面，格式同 eval/villages/
├── train.txt     要訓練的畫面，每行一個 `file`
└── val.txt       用來選 checkpoint 的畫面
```

由 `pseudo_label` 用偵測器 checkpoint 標註的真實日間村莊畫面。每張畫面的 `file` 是相對於 `data/coc/` 的路徑（如 `raw/screens/20261130_scout_farming/<name>.png`），清單用同樣的路徑稱呼畫面，所以圖片留在 `raw/`，不會被複製。最終分數達 `keep_score`（0.7）的建築偵測成為帶 `class_id` 與 `key` 的框；其他最終分數或中心分數達 `ignore_score`（0.3）的偵測（包含單位圖片）成為 `unit` 與 `key` 為 null、`style` 為 `ignore` 的框，每個 `ignore_regions`（預設為卡片列 `[0, 728, 1600, 900]`，每張偵查畫面上都會顯示偵查者自己的軍隊）也是。加上 `army=true` 則改讀畫面資料夾裡的 `armies.json` 或 `army.json`，把卡片列裡非邊緣的戰鬥卡片標上已知單位類別，不再忽略卡片列。每個框另帶該偵測的 `score`。依 `seed` 挑出的 `val_count`（50）張畫面進 `val.txt`，其餘進 `train.txt`。同時在 `eval/` 底下（依檔名或內容）的畫面會被拒絕，已存在的資料夾也是。

```bash
uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=20261201_scout_pseudo-v1 'frames=${paths.coc_data_dir}/raw/screens/20261130_scout_farming/*.png'
uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=20261201_armies_pseudo-v2b 'frames=${paths.coc_data_dir}/raw/screens/20261201_scout_armies/*.png' army=true
```

### 資料集版本

`configs/data/dataset/<名稱>.yaml` 指定一次訓練讀的東西：`synthetic_dirs`、訓練用真實畫面的 `train_lists`，以及用來選 checkpoint 的 `val_lists`。新的資料版本就是在這裡加一個新檔案，用 `data/dataset=<名稱>` 選用；`village_v2.yaml` 是 `village_v2` 訓練與驗證用的資料（`synthetic/20261201_village_20k` 的 20,000 張畫面，加上 `labels/20261201_scout_pseudo-v1` 的 `train.txt` 450 張與 `val.txt` 50 張），`village_v3.yaml` 改用三批 `pseudo-v2b` 偵查標註集（1,801 張訓練與 200 張驗證畫面，軍隊批附帶卡片列單位標註），`village_v4.yaml` 改採 `v3` 重標的同批切分（`pseudo-v3`），`village_v5.yaml` 改採 `v4c` 重標的 `pseudo-v4`（171,129 個標註框），`village_v5_lite.yaml` 使用 `v5` 重標的 `pseudo-v5`（173,464 個標註框），`village_v6.yaml` 結合 `synthetic/20261203_village_v6_20k`（氣泡、夜世界雜物、去背精靈）與 `pseudo-v5`，`village_v6_lite.yaml` 在 `synthetic/20261203_village_v6_20k` 上配對 `pseudo-v6`（174,281 個正樣本框與 2,282 個忽略框），而 `village_v7.yaml`（由 `village_v7` 與 `village_v7_lite` 共用）結合 `synthetic/20261213_village_v7_day`（17,977 張日間合成畫面）與 `synthetic/20261213_village_v7_6k`（6,000 張含夜世界建築標註的雙世界合成畫面），搭配 `labels/20261213_night_pseudo_v7a`（527 張真實夜世界開局）與 `pseudo-v6`。只要任何列出的檔案、任何合成集，或任何背景、HUD 來源、編輯器地板位於 `eval/` 底下，載入就會被拒絕。

### 資料從哪來

| 資料夾                                                | 產生端                                                                                | 需要                                                                                                                            |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `raw/art/icons/`                                      | `ai_coc dataset icons --dir data/coc/raw/art/icons`                                   | Windows，執行中並已安裝遊戲的 MuMu Player 12 或 LDPlayer 14（從模擬器讀遊戲本身的檔案）；不碰任何畫面、不花任何東西             |
| `raw/art/buildings/`                                  | `ai_coc dataset buildings --dir data/coc/raw/art/buildings`                           | 同上；幾分鐘                                                                                                                    |
| `raw/art/bubbles/`                                    | `ai_coc dataset bubbles --dir data/coc/raw/art/bubbles`                               | 同上；切出頂端資源/狀態氣泡與遮擋覆蓋層                                                                                         |
| `raw/screens/<YYYYMMDD>_<來源>_<內容>/`               | `ai_coc dataset scout --dir data/coc/raw/screens/<YYYYMMDD>_scout_<內容> --count 100` | 同上，遊戲為 1600x900，而且會操作遊戲：一個接一個搜尋對手，每次搜尋都花金幣（`--keep-gold` 設定停止的下限）；每一批用新的資料夾 |
| `raw/backgrounds/`                                    | 空村莊的截圖，手動保存                                                                | 無法重新產生                                                                                                                    |
| `eval/battle_cards/`、`eval/menus/`、`eval/villages/` | 由人工或 agent 標註                                                                   | 無法重新產生                                                                                                                    |
| `synthetic/<YYYYMMDD>_<名稱>_<數量>/`                 | `uv run --no-sync synthesize name=<名稱> count=<數量>`                                | `raw/art/` 與 `raw/screens/`；依其 `set.json` 重畫                                                                              |
| `labels/<YYYYMMDD>_<來源>_<標註者>/`                  | `uv run --no-sync pseudo_label ckpt_path=<ckpt> name=<名稱>`                          | 訓練好的村莊偵測器 checkpoint 與 `raw/screens/`                                                                                 |

`icons` 與 `buildings` 會在 `--dir` 裡建一個以遊戲版本命名的資料夾，同版本再跑一次會取代它。遊戲更新後兩個都再跑一次；`scout` 與 `eval/` 照常可用。`eval/` 與 `raw/` 底下的畫面無法重新產生，請自行備份，手動保存的 `raw/backgrounds/` 也是；`raw/art/` 可以重新產生。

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

## 單位圖示偵測器

偵測器的輸入是整張畫面，輸出畫面上每個單位圖片的框，各附單位（遊戲版本 19.32.4 共 144 類，英雄與其技能圖示算同一類）與分數，不論遊戲把圖片畫在哪裡、畫多大：戰鬥卡片列、軍隊編輯的卡片與小圖、已儲存的軍隊、增援視窗、聊天請求。不必先把圖片切出來。它是單階段、無 anchor 的網路：特徵金字塔在 8 x 8 px 的格子上預測每一格是圖片中心的可能性、圍住它的框與單位。

訓練只用合成畫面。十張裡有六張是戰鬥畫面，依遊戲的排法放一列 1 到 14 張合成卡片（卡片間距 120 到 127 px，部隊、援軍部隊、攻城機器、英雄、法術之間留較寬的間隔，卡片列捲動超出畫面邊緣時卡片被切掉，最後一張後面有空格）。其餘是選單：視窗與面板上排著格狀或互相重疊成列的單位小圖，寬 44 到 200 px，帶著那些畫面會加的標記（數量、等級徽章、資訊按鈕、人口或費用欄），有些變灰或半透明，旁邊還有不含單位的誘餌小圖與小徽章，代替英雄裝備與寵物，一律不框。兩種畫面的背景戰場都取自 `raw/screens/20261130_scout_farming/`。

測試用訓練從不使用的真實畫面：`eval/battle_cards/frames/` 裡 77 張標註好的戰鬥畫面，是必須持續通過的門檻；以及 `eval/menus/` 裡的畫面，每個框都標記其圖片樣式，所以報告會分樣式各自計分。

```text
data/coc/eval/menus/
├── labels.json   每張畫面：檔案、畫面種類、村莊，以及各個框（像素座標、單位英文名稱，或不計分的框為 null、樣式）
└── frames/       這些畫面
```

### 訓練

```bash
uv run --no-sync train experiment=unit_icons data.num_workers=24
```

訓練速度取決於畫面的繪製，所以在 CPU 有餘裕時盡量多給載入行程。張數與等級用系統字型繪製（Windows 的 Impact、Arial Black、Arial Bold、Segoe UI Black，或 Linux 上的 DejaVu Sans Bold，都不存在時改用 Pillow 自帶字型）。訓練結束時會以最佳 checkpoint 在真實畫面上測試，該次執行的輸出目錄會有 `detect_report.json` 與 `detect_review.png`。報告包含 IoU 0.5 的 mAP；找到且單位正確、找到但單位錯誤、漏掉的圖片數；沒有單位圖片卻框出的數量；依畫面種類的同樣數字，以及依圖片樣式的正確、錯誤、漏掉數；各單位的計數；以及每個錯誤所在的畫面與框。檢視圖把錯誤最多的畫面排最前，裁到其框的範圍並畫出每個框：綠色正確，紅色單位錯誤（附正確單位），橘色該處沒有單位，藍色碰到畫面左右邊緣而該處沒有標註的框（標註不含被畫面切掉的卡片，所以另計而不算錯誤），洋紅色漏掉的圖片。

### 評估與推論

```bash
uv run --no-sync evaluate experiment=unit_icons trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict experiment=unit_icons trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
```

`predict` 讀取 `data.predict_dir` 裡的每張 PNG、JPEG 或 WebP 畫面（省略時讀標註好的戰鬥畫面），把每張畫上框與單位名稱後寫到該次執行輸出目錄的 `predictions/` 下，並把所有框寫成 `detections.json`：每張畫面的名稱、村莊、尺寸與偵測結果（畫面像素座標的框、類別索引、key、英文名稱與分數），由強到弱排列。畫面的村莊取自畫面旁的 `worlds.tsv`（不含副檔名的檔名、一個 tab、`day` 或 `night`）；沒列出的畫面當作 `data.default_world`，未設定時為 `day`。

### 匯出

產生 `coc-unit-icons.onnx` 與其標籤對照，並檢查 ONNX Runtime 與 PyTorch 在每張真實畫面上一致（`export` 會自動從實驗設定推導 `input_shape` 與 `output_names`）：

```bash
uv run --no-sync export experiment=unit_icons ckpt_path=/path/to/checkpoint.ckpt output_path=/path/to/coc-unit-icons.onnx
```

### 使用偵測器

- **輸入**：整張畫面縮放到 1024x576（雙線性，與 Pillow 的 `resize` 相同），以 RGB 除以 255 排成 `(batch, 3, 576, 1024)` 的 float32 張量。其他長寬比的畫面直接拉伸到這個尺寸。
- **輸出**：`boxes` `(batch, 100, 4)`，`x1, y1, x2, y2` 以畫面寬高的比例表示；`scores` `(batch, 100)`，網路認為該處是單位圖片中心的把握，由強到弱；`class_logits` `(batch, 100, 144)`，順序同標籤對照。最後一個偵測之後的列全為零。
- **解碼**：去掉分數為 0 的列；把 `world` 不是畫面上那座村莊的類別 logit 設為負無限大，取 softmax，保留最佳類別與其機率 `p`；偵測的最終分數是 `score x p`，低於 0.7 的不是單位圖片。不需要 NMS：網路只保留分數高於周圍八格的格子，並丟掉與更強的框重疊超過一半（IoU 0.5）的框，所以一張圖片只會產生一列。框乘以畫面寬高即為像素座標。

標籤對照的 `input` 與 `output` 區段也記載這些數字。

## 村莊偵測器

同一個網路也找出主村莊的建築，並附上等級（所有 `kind: building`、`world: day` 的 `class_id`，19.32.4 版共 487 個，接在 144 個單位類別之後），在 `village_v6` 新增 28 個頂端氣泡類別（共 659 類），並在 `village_v7` / `village_v7_lite` 接續附加 246 個建築大師基地建築類別（`data.night_buildings=true`、`world: night`，共 905 類，原有 `0..658` 索引不變）。城牆、陷阱、障礙物與裝飾不是類別；`village_v6` 下的建築大師基地戰鬥畫面以不計分的夜世界建築、城牆與地表紋理（`world: night`、`label: -2`）抑制誤報，而 `village_v7` 則在兩種縮放倍率與兩階段開局下完整標註夜世界建築。

沒有任何來源提供真實畫面上建築的位置，所以只用合成畫面訓練，由[村莊地圖幾何](#%E6%9D%91%E8%8E%8A%E5%9C%B0%E5%9C%96%E5%B9%BE%E4%BD%95)用 `raw/art/buildings/` 的圖畫出：

- **村莊。** manifest 的 `ground` 圖片（偶爾也用 `raw/backgrounds/` 裡佈局編輯畫面的地面），調整色調來代表其他場景，每格隨機 24 到 30 px，地圖中心落在畫面中心附近的任意位置。每個基地有一個等級，各種建築的數量大約和真實基地一樣（一座大本營、最多六座金礦、很少出現隱形電磁塔，因為偵查時看不到），每棟都取該種建築裡最接近這個等級的類別，有些基地則不分等級；城牆也跟著這個等級。四個基地裡有三個照玩家的蓋法擠在一起：一個大小剛好以真實基地的密度裝下所有建築的方格，四周與中間有城牆，建築放在裡面，墓碑散在建築之間，擠不進去的放到城牆外。其餘的建築散在 44 格見方內或往中間擠，配上成段與成圈的城牆。樣式隨機（砲塔方向、填充程度、另一種模式），合圖前會移除加法發光黑框底色，有的建築底下墊一塊較暗的佔地色塊，障礙物多半落在外圍一圈，裝飾到處都有，一律不框。沒有陷阱：對手的陷阱是看不見的。建築周圍一格內戰鬥時不能下兵的地面會變暗，常常是一格一格的棋盤紋，外面圍一條細紅線；部落城堡上方多半有部落徽章（帶等級）和大字描邊的部落名稱。
- **畫面。** 主村莊戰鬥畫面把每張真實戰鬥與偵查畫面共有的 HUD 蓋在村莊上，這個 HUD 是從 `raw/screens/` 的真實主村莊畫面中最多 48 張切出來的（各畫面之間不變的部分；建築測試畫面不用），寫上隨機名稱與戰利品，並像單位偵測器一樣加上卡片列。被 HUD 或卡片列遮住的建築，依露出的部分框起來，大半被遮住的建築是不計入成績的框。選單與建築大師基地畫面在 `village_v6` 下改鋪不計分的夜世界建築與地面雜物；不再有真實畫面借出戰場，`raw/screens/` 底下的畫面空出來可以拿來測試。

測試仍用單位測試畫面，每張畫面只對單位圖片計分；也用 `eval/villages/`，只對建築計分：報告多一個 `building_types`，計數相同，但每個類別換成其建築，所以等級找錯的建築在這裡算對，在主要計數裡算錯。`styles` 給每種佔地大小各自的計數。

```bash
uv run --no-sync train experiment=village_v7
uv run --no-sync evaluate experiment=village_v7 trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict experiment=village_v7 trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
uv run --no-sync export experiment=village_v7 ckpt_path=/path/to/checkpoint.ckpt output_path=/path/to/coc-village.onnx
```

每一代的完整設定集中在 `configs/experiment/village_v*.yaml`，而 `configs/model/` 只保留任務基底檔（`mnist`、`unit_icons`、`village`）。`village_v1` 只用合成畫面訓練；`village_v2` 至 `village_v7_lite` 改從合成集與偽標註真實畫面讀檔訓練（設定位於 `configs/data/dataset/village_v*.yaml`，每個 batch 混入真實畫面，`village_v5` 至 `village_v7_lite` 為 `real_share=0.45`，其餘為 `0.3`，由 2 個 loader worker 做最多 `real_zoom` 1.25 倍縮放，再於 GPU 上以 `data.gpu_augment=true` 執行批次畫面劣化與色彩抖動），不讀取 `eval/`，只依驗證清單上建築的 `val/right` 挑選 checkpoint。目前旗艦 `village_v7`（`mobilenetv4_conv_medium`、`width=160`、16 個 epoch）與高幀率 `village_v7_lite`（`mobilenetv4_conv_small`、`width=128`、12 個 epoch）共用 `configs/data/dataset/village_v7.yaml`，涵蓋全部 905 個雙世界類別（`data.night_buildings=true`），並保留選用的教師軟蒸餾（`model.teacher_ckpt`、`model.distill_weight`、`model.distill_temp`）。

```bash
uv run --no-sync train experiment=village_v6                                                # 659 類日間旗艦（氣泡 + 夜世界雜物，width=160）
uv run --no-sync train experiment=village_v6_lite                                           # 659 類日間高幀率 Lite 規格於 pseudo-v6
uv run --no-sync train experiment=village_v7                                                # 905 類雙世界旗艦（主村莊 + 夜世界，width=160）
uv run --no-sync train experiment=village_v7_lite                                           # 905 類雙世界高幀率 Lite 規格
```

輸入與解碼都和單位偵測器相同，只是每張輸出 300 列而不是 100 列（一座滿的基地有遠超過 100 棟建築），`village_v7` / `village_v7_lite` 每列輸出 905 個 logit（`village_v6` / `village_v6_lite` 為 659 個，`village_v1`–`village_v5_lite` 為 631 個）。標籤對照依序列出單位（`0..143`）、主村莊建築（`144..630`、`world: day`）、頂端氣泡（`631..658`，依村莊展開為 `world: day` 與 `world: night` 條目）與建築大師基地建築（`659..904`、`world: night`），解碼時透過 `world` 遮罩即可乾淨區分日夜兩座村莊的建築類別。

### 從資料到驗證過的模型

整條流程只需要這個 repo 與 `data/coc/`。每一步只讀 `data/coc/` 與傳給它的 checkpoint 路徑，執行結果寫在 `logs/<task>/runs/<日期>_<時間>/`（`paths.log_dir`）。

1. **準備 `data/coc/`。** 它被 git 忽略，每台機器自行放入：`raw/art/icons/<遊戲版本>/`、`raw/art/buildings/<遊戲版本>/` 與每批偵查一個日期資料夾的 `raw/screens/` 來自 `ai_coc dataset icons`、`ai_coc dataset buildings` 與 `ai_coc dataset scout`（見[資料從哪來](#%E8%B3%87%E6%96%99%E5%BE%9E%E5%93%AA%E4%BE%86)）；`eval/` 與 `raw/backgrounds/` 是手動保存的，無法重新產生。放在別處時把 `paths.coc_data_dir` 指過去。

2. **安裝** GPU 與 ONNX extras：

    ```bash
    uv sync --extra cu132 --extra onnx --all-groups
    ```

3. **畫一組合成集**到 `synthetic/<YYYYMMDD>_<名稱>_<數量>/`：

    ```bash
    uv run --no-sync synthesize name=20261201_village_20k count=20000
    ```

4. **用 checkpoint 標註真實畫面**到 `labels/<YYYYMMDD>_<來源>_<標註者>/`，由 `train.txt` 與 `val.txt` 列出兩部分的畫面：最終分數 0.7 以上的建築偵測成為標註；其他最終分數或中心分數 0.3 以上的偵測，以及卡片列 `[0, 728, 1600, 900]`，成為不計分的框（資料夾帶有 `army.json` / `armies.json` 時可加 `army=true` 改為標註卡片列裡非邊緣的單位）；同時是測試畫面的畫面會被拒絕。執行時帶入對應標註用 checkpoint 的 `experiment=village_v*`：

    ```bash
    uv run --no-sync pseudo_label experiment=village_v5 ckpt_path=/path/to/checkpoint.ckpt name=20261202_scout_pseudo-v5 'frames=${paths.coc_data_dir}/raw/screens/20261201_scout_armies/*.png' army=true
    ```

5. 在 `configs/data/dataset/<名稱>.yaml` **指定資料**（合成集、訓練清單與驗證清單），例如 `village_v5.yaml`，然後在上面**訓練**對應的 `experiment=village_v*`（換代一律從 `model.init_weights=null` 重頭訓練）。驗證標註就是標註用 checkpoint 自己有把握的偵測，所以只有在測試集上看得出突破：

    ```bash
    uv run --no-sync train experiment=village_v5
    ```

6. **為測試集評分**（`eval/battle_cards/`、`eval/menus/`、`eval/villages/`），前面任何一步都不讀它們。執行會寫出 `detect_report.json`（在 `model.score_threshold`（0.7）下的計數，分類別、分佔地大小、也分建築種類）與 `detect_review.png`；加上 `model.score_threshold=0.3` 則改在 0.3 計數：

    ```bash
    uv run --no-sync evaluate experiment=village_v5 trainer=gpu ckpt_path=/path/to/checkpoints/epoch_007.ckpt
    ```

7. **匯出** ONNX，標籤對照寫在旁邊的 `<名稱>.labels.json`：

    ```bash
    uv run --no-sync export experiment=village_v5 ckpt_path=/path/to/checkpoints/epoch_007.ckpt output_path=/path/to/coc-village.onnx
    ```

## 可部署場地分割

獨立的主村莊密集分割流程（`FieldNet` + `FieldLitModule`）在 stride 2（`576 x 1024` 輸入對應 `288 x 512` 輸出）預測 3 個通道：`playable`（50x50 菱形戰場）、`no_deploy`（紅線與向外擴張 1 格的不可下兵格）與 `wall`（精確 `1x1` 城牆格佔地）。真值與偽標註遮罩以 RGB PNG 儲存，每通道數值為 `{0, 128, 255}`（`0` 負例、`128` 忽略、`255` 正例），搭配 `labels.json` 與選用的 `train.txt` / `val.txt` 清單。

- **準備真實晶格標註與凍結測試集**：從 `raw/lattice/*.json` 產生 `eval/field/` 與 `labels/20261207_field_lattice_v1/`：

    ```bash
    uv run --no-sync prepare_field_labels
    ```

- **繪製合成場地資料**（含隨機城牆隔間、紅線開關變化、深色石板/水底草地多樣性與條件式 HUD 按鈕遮罩處理）：

    ```bash
    uv run --no-sync synthesize_field name=20261208_field_v3_15k count=15000
    ```

- **對真實日間畫面產生偽標註**：使用雙向水平翻轉 TTA、幾何邊界鉗制（`no_deploy` 在 `[2, 48]` 外或 `y >= 727`、`wall` 在 `[3, 47]` 外或 `y >= 727` 一律設為 `0`）、啟用 HUD 按鈕遮罩鉗制（`clamp_hud_buttons=true`）與等距紅線偽空洞閉合（`close_false_holes=true`）：

    ```bash
    uv run --no-sync pseudo_label_field experiment=field_v2 ckpt_path=/path/to/checkpoint.ckpt name=20261208_field_pseudo_v3
    ```

- **訓練、評估、推論與匯出**（`field_v3` 旗艦 `mobilenetv4_conv_medium` 與 `field_v3_lite` 高幀率 `mobilenetv4_conv_small`）：

    ```bash
    uv run --no-sync train experiment=field_v3
    uv run --no-sync train experiment=field_v3_lite
    uv run --no-sync evaluate experiment=field_v3 trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
    uv run --no-sync predict experiment=field_v3 trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
    uv run --no-sync export experiment=field_v3 ckpt_path=/path/to/checkpoint.ckpt output_path=/path/to/coc-field.onnx
    ```

### `field_night_v1`

```text
raw/night/20261212_geometry/{camera,val_camera}.csv   file, stage, scene, cx, cy, pitch, u_basis, v_basis
raw/night/20261212_geometry/tiles.json              buildings, walls (tile coordinates by frame)
labels/20261212_night_field_sprites/                 inner_ground (34 x 34), no_deploy, wall
eval/night_field/, eval/night_field_followup/        inner_ground, no_deploy, wall
```

```bash
uv run --no-sync python -m scripts.prepare_night_ground
uv run --no-sync synthesize_field world=night name=20261212_night_field_v1_2400 count=2400 seed=3201
uv run --no-sync synthesize_field world=night name=20261212_night_field_v1_eval150 count=150 seed=3299
uv run --no-sync train experiment=field_night_v1
uv run --no-sync evaluate experiment=field_night_v1 ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync export experiment=field_night_v1 ckpt_path=/path/to/checkpoint.ckpt output_path=/path/to/night-field.onnx
```

第一通道僅涵蓋 34x34 內場地，外圍可下兵邊界尚未完成實機驗證；夜世界 checkpoint 需搭配對應的 `field_night_v1` 實驗設定使用。另兩個通道由合成佈局與訓練集的精靈比對學習；真實畫面的不可下兵參考來自已標註建築與城牆佔地向外擴張一格的結果，因此其分數衡量與該幾何規則的一致度。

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
