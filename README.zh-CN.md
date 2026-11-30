<div align="center" markdown="1">

# CoC Vision

[![PyPI version](https://img.shields.io/pypi/v/coc-vision.svg)](https://pypi.org/project/coc-vision/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/coc-vision) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/coc-vision/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/coc-vision/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/coc-vision.svg)](https://github.com/Mai0313/coc-vision/graphs/contributors)

</div>

为 [Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 打造的《部落冲突》视觉模型：战斗卡片分类器，以及在任何画面上找出单位图片与主村庄建筑（附等级）的检测器，以 PyTorch Lightning + Hydra 训练、以 `uv` 管理。项目由 [Mai0313/lightning-hydra-template](https://github.com/Mai0313/lightning-hydra-template) 创建，保留其 MNIST 示例作为模板的端到端检查。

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

## 数据格式

模型训练与测试用的一切都放在同一个文件夹 `data/coc/`，这个仓库不读它以外的任何路径。这个文件夹（见下）加上导出的模型（ONNX 文件与其标签文件）就是与游戏工具之间的全部接口：生成端把文件夹填好，训练好的模型再以 ONNX 交回去。[Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 是这个格式的一个生成端；任何能写出相同文件夹与 manifest 的工具都可以。这些数据是游戏本身的美术与画面，所以 `data/` 底下的东西绝不提交。

```text
data/coc/
├── art/                    来自游戏本身的文件，可重新生成
│   ├── icons/<游戏版本>/       卡片图，每个单位一张透明 PNG
│   └── buildings/<游戏版本>/   每栋建筑、城墙、陷阱、障碍物与装饰在村庄地图上的图
├── screens/                真实画面，未标注
│   ├── scout/day/          其他玩家主村庄的真实画面
│   └── backgrounds/        空村庄画面
├── synthetic/              本 repo 画出的合成画面，可重新生成
│   └── <名称>/             一组合成画面
├── pseudo/<name>/          由 checkpoint 标注的真实画面，供训练用
└── exams/                  有标注的真实画面，无法取代
    ├── battle_cards/       真实战斗卡片与其标注
    ├── menus/              测试检测器用的标注画面
    └── villages/           测试建筑类别用的标注村庄画面
```

按数据来源分成五组。`art/` 切自游戏本身的文件，可以随时重新生成。`screens/` 是没人标注过的真实画面。`exams/` 是有标注的真实画面，由人工或 agent 标注，无法重新生成，请自行备份。`synthetic/` 放本 repo 用 `art/` 与 `screens/` 画出的合成画面组，每组都记下怎么重画一次。`pseudo/` 是用训练好的 checkpoint 标注 `screens/` 里的画面，可由两者重新生成。

`paths.coc_data_dir` 可以整个搬走。每台机器在 `configs/local/default.yaml`（git 会忽略）设置一次，或单次运行传入：

```yaml
# @package _global_
paths:
  coc_data_dir: D:/coc-data
```

每个 manifest 里的图片路径都相对于该 manifest 所在的文件夹。`world` 是 `day`（主村庄）或 `night`（建筑大师基地）。数据配置文件把 `icons_dir` 指向版本文件夹（`art/icons/19.32.4`）；游戏更新后重新生成文件夹，并改掉该版本。

### `art/icons/<游戏版本>/`

```text
art/icons/19.32.4/
├── manifest.json
├── overview.png      所有图标放在同一张总览图
├── day/{troops,super_troops,spells,siege_machines,heroes,event}/<Name>.png
└── night/{troops,heroes}/<Name>.png
```

`manifest.json` 含 `game_version` 与 `icons`，每张图一条（19.32.4 共 152 条）：`file`、`world`、`kind`（`troops`、`super_troops`、`spells`、`siege_machines`、`heroes` 或 `event`）、`ability`（英雄技能图标为 true，与其英雄同一类）、`name`、`en` 与 `zh`（取自游戏数据表的名称）、`data_id` 与 `export`（游戏自己对这张图的名称）。类别就是单位，英雄与其技能图标算同一类，共 144 类。

### `art/buildings/<游戏版本>/`

```text
art/buildings/19.32.4/
├── manifest.json
├── overview.png      每个类别各一张
└── day|night/<kind>/<Name>/<class_id>__<variant>.png
```

每栋建筑在村庄地图上的样子，透明 PNG，以游戏自己的比例绘出（19.32.4 共 4,897 张）。`manifest.json` 含 `game_version`、`tile_units`（地图一格涵盖多少个图片像素：56）与 `images`，每张图一条：`file`、`world`、`kind`（`building`、`wall`、`trap`、`obstacle`、`decoration` 或 `ground`，最后一种是村庄的草地与地面，属于背景）、`name`、`en`、`zh`（游戏没有命名时为 null）、`data_id`（同样可能为 null）、`class_id`、`levels`（外观相同的第一级与最后一级）、`variant`、`footprint`（`[宽, 高]`，单位是格，`decoration` 与 `ground` 为 null）、`anchor`（`[x, y]`，图片中其占地后角所在的像素，见[村庄地图几何](#%E6%9D%91%E5%BA%84%E5%9C%B0%E5%9B%BE%E5%87%A0%E4%BD%95)）与 `export`。

`variant` 为 `base` 表示普通图。会瞄准的防御建筑有 `turret00` 到 `turret15`（16 个方向），有第二种模式的另有 `alt_base` 与 `alt_turret00` 到 `alt_turret15`；矿与仓库有 `empty`、`half`、`full`；城墙零件是 `post`、`link1` 到 `link3` 与 `corner*`。[村庄检测器](#%E6%9D%91%E5%BA%84%E6%A3%80%E6%B5%8B%E5%99%A8)的合成村庄画面就是用这个文件夹画的。

### `exams/battle_cards/`

```text
exams/battle_cards/
├── cards.json   [{card, frame, box, world, centre, ...}]
├── truth.json   {卡片 id: 单位英文名称}
├── cards/       <卡片 id>.png，卡片切图（112 x 153）
└── frames/      <frame>.png，卡片所切自的 1600 x 900 战斗画面
```

`box` 是战斗画面像素中的 `[x1, y1, x2, y2]`，`centre` 是卡片的中心 x。这些画面也当作合成卡片后面的战场背景，同时是检测器必须通过的测试。`frames/worlds.tsv` 是可选的，用来指定画面属于哪座村庄（不含扩展名的文件名、一个 tab、`day` 或 `night`）；没列出的画面视为 `day`。

### `screens/scout/day/`

未标注的 1600 x 900 PNG，每个文件是一个对手的主村庄画面。检测器的合成画面借用其战场区域。

### `exams/menus/`

```text
exams/menus/
├── labels.json   {"screens": [{file, screen, world, boxes: [{box, unit, style}]}]}
└── frames/       这些画面
```

`screen` 是画面种类（`army`、`donate` 等），`box` 是像素中的 `[x1, y1, x2, y2]`，`unit` 是单位英文名称，不计入成绩的框为 null，`style` 是图片的画法。

### `exams/villages/`

版面与 `exams/menus/` 相同，是不同村庄的真实主村庄战斗或侦查画面，每栋建筑都框起来。`unit` 放建筑在 buildings manifest 里的 `class_id`（如 `Cannon_13`），藏得太深而不值得要求检测器找到的建筑为 null；`screen` 是 `village`，`style` 是占地（`2x2`、`3x3` 或 `4x4`）。框涵盖建筑图片露出的部分，被 HUD 或卡片列遮住的地方会被切掉。城墙、陷阱、障碍物与装饰不框。

### `screens/backgrounds/`

空的主村庄整张 1600 x 900 PNG 画面：没有建筑，没有军队。`empty-base-edit-as-left.png` 是画着格线的布局编辑画面，下方的 26.0 px 格宽就是在这张上量的；村庄检测器把它的地面（按钮之间、托盘之上的部分）垫在部分合成村庄底下，这里没有其他文件会被读取。

### `synthetic/<名称>/`

```text
synthetic/<名称>/
├── set.json      这组是怎么画的
├── labels.json   每张画面的框，格式同 exams/*/labels.json
├── hud.png       盖在主村庄战斗画面上的 HUD
└── frames/       <index>.jpg，1024 x 576
```

由 `synthesize` 一次写出的一组合成画面，种类与比例和[村庄检测器](#%E6%9D%91%E5%BA%84%E6%A3%80%E6%B5%8B%E5%99%A8)训练时实时画的一样：村庄建筑都框起来并带卡片列的主村庄战斗画面、菜单画面、建筑大师基地画面，建筑涵盖每个等级。画面是干净的，尺寸就是网络的输入大小，JPEG 质量为 `quality`（默认 92）：训练时加的模糊、噪声与压缩不在里面。

`labels.json` 和 `exams/*/labels.json` 一样列出 `screens`：`frames/` 下的 `file`、`screen`（`battle` 或 `menu`）、`world` 与 `boxes`，另外每张画面带 `index`。每个框有 `box`（画面的像素坐标）、`unit`（单位的英文名或建筑的 `class_id`；藏得太深而不值得要求检测器找到的建筑为 null）、`key`（label map 里该类别的 key，同样情况为 null）与 `style`（单位图片为 `battle` 或 `tile`，建筑为占地，null 框为 `building`）。

`set.json` 记录 `seed`、`count`、`image_size`、`quality`、画这组用的数据设置（路径相对于 `data/coc/`）、切 HUD 用的画面、按顺序排列的类别 key 与 commit。第 `i` 张只由 seed 与 `i` 决定，HUD 只切一次并存成 `hud.png`，所以中断的运行会从中断处接着画，`count` 调大会补上缺的画面，同一个 commit 与设置会画出同一组；用不同设置写进同一个文件夹会被拒绝。

```bash
uv run --no-sync synthesize name=village-a count=2000             # 6 个 worker 进程，优先级低于普通
uv run --no-sync synthesize name=village-a count=20000 workers=12  # 补上缺的画面
```

### `pseudo/<name>/`

```text
pseudo/<name>/
├── pseudo.json   标注时用的 checkpoint、阈值、区域与画面 glob
├── train/        labels.json 与 frames/，格式同 exams/villages/
└── val/          同上，用来选 checkpoint
```

由 `pseudo_label` 用检测器 checkpoint 标注的真实主村庄画面。最终分数达到 `keep_score`（0.7）的建筑检测成为带 `class_id` 与 `key` 的框；其他最终分数或中心分数达到 `ignore_score`（0.3）的检测（单位图也算）成为 `unit` 与 `key` 为 null、`style` 为 `ignore` 的框，`ignore_regions` 的每一块也是（默认是卡片行 `[0, 728, 1600, 900]`，每张侦察画面上都显示侦察者自己的军队）。每个框也带着检测的 `score`。按 `seed` 抽出 `val_count` 张（50）放进 `val/`，其余放进 `train/`，从读取处建立硬链接。同时存在于 `exams/` 下的画面（按文件名或内容）会被拒绝，已存在的文件夹也会。

```bash
uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=scout-v1 'frames=${paths.coc_data_dir}/screens/scout/day/*.png'
```

### 数据从哪来

| 文件夹                                                   | 生成方式                                                            | 需要                                                                                                                  |
| -------------------------------------------------------- | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `art/icons/`                                             | `ai_coc dataset icons --dir data/coc/art/icons`                     | Windows、已打开并装好游戏的 MuMu Player 12 或 LDPlayer 14（它从模拟器上读游戏自己的文件）；不碰画面，不花资源         |
| `art/buildings/`                                         | `ai_coc dataset buildings --dir data/coc/art/buildings`             | 同上；需要几分钟                                                                                                      |
| `screens/scout/day/`                                     | `ai_coc dataset scout --dir data/coc/screens/scout/day --count 100` | 同上，游戏须为 1600x900，而且它会操作游戏：一个对手接一个对手搜索，每次搜索都花金币（`--keep-gold` 设置停下来的底线） |
| `exams/battle_cards/`、`exams/menus/`、`exams/villages/` | 人工或 agent 标注                                                   | 无法重新生成                                                                                                          |
| `screens/backgrounds/`                                   | 空村庄的截图，手动保存                                              | 无法重新生成                                                                                                          |
| `synthetic/<名称>/`                                      | `uv run --no-sync synthesize name=<名称> count=<n>`                 | `art/` 与 `screens/`；可按 `set.json` 重画                                                                            |
| `pseudo/<name>/`                                         | `uv run --no-sync pseudo_label ckpt_path=<ckpt> name=<name>`        | 训练好的村庄检测器 checkpoint 与 `screens/scout/day/`                                                                 |

`icons` 与 `buildings` 会在 `--dir` 里建一个以游戏版本命名的文件夹，同一版本再跑一次会整个换掉。游戏更新后两个都重跑一次；`scout` 与 `exams/` 不受影响。`exams/` 无法重新生成，请自行备份，手动保存的 `screens/backgrounds/` 也一样；`art/` 可以重新生成。

## 村庄地图几何

把建筑画到村庄画面上要用的数据，每一项都注明在哪里量的。画面都是 1600 x 900。

- **格线。** 地图的两个方向斜率为 0.75（`y = ±0.75x`），所以一格是宽度两倍于高度的菱形。量法：在空的布局编辑画面上拟合格线，斜率从 0.70 扫到 0.80 在 0.75 达到峰值；再到真实战斗画面上，沿红色部署线扫描，同样没有偏离 0.75。
- **格子大小。** 在布局编辑画面上一格宽 26.0 px，把拟合出的线画上去之后经目视确认完全吻合。在真实战斗画面上一格宽 25.5 到 27.9 px：每场战斗的缩放不同，所以格线必须逐张画面拟合，没有固定的周期或原点。一格的高是宽的 0.75 倍。
- **地图大小。** 地图是 50 x 50 格。可建造的方形是第 3 线到第 47 线之间的 44 格，在真实战斗画面上量得：默认场景中平滑的棋盘格草地刚好从第 3 线开始、到第 47 线结束，外侧 3 格宽的带状区是粗糙的草，棋盘格类场景显示的也是同样的 44 格。
- **红色部署线。** 红线沿着格子边缘走，绝不超出第 2 线与第 48 线之外：建筑保留一格不可部署的边距，所以盖到 44 格方形边缘的村庄，其最外侧的红线落在第 2 线与第 48 线上。在 90 张真实战斗画面上量得：红色笔画的直线像素落在拟合线 1.5 px 以内（中位数 91%）。
- **锚点。** 建筑图的 `anchor` 是其占地的后（上）角，水平居中。证据：2 x 2、3 x 3、4 x 4 占地的底座图案中心分别位于锚点下方 1、1.5、2 格，而在真实侦察画面上，4 x 4 大本营图片的底部刚好对上其占地的前角。
- **绘制比例。** `每格像素 ÷ tile_units`，`tile_units` 取自 buildings 的 manifest（56）。每格 26.0 px 时约为 0.46；在真实侦察画面上拟合出的精灵比例是 0.465。
- **建筑摆放。** 占地有 1 x 1（城墙、小陷阱）、2 x 2、3 x 3 与 4 x 4 格。依占地前角由后往前绘制，并放在 44 格方形之内。
- **尚未测量。** 建筑大师基地的镜头与地图大小，以及少数精灵（攻城工坊 1 级、炸弹塔 13 级）在游戏里是否同样偏离其占地中心至多半格。

## 战斗卡片分类器

模型识别一张战斗卡片是哪个单位，覆盖两座村庄：每个单位一类（游戏版本 19.32.4 共 144 类），英雄与其技能图标算同一类。训练只用由单位图标画出的合成卡片，测试则用从真实战斗画面切下、人工标注的卡片。这些数据是游戏本身的美术，只留在自己的机器上，绝不进入此仓库；checkpoint、导出的模型与由它们画出的检视图也一样。

### 数据

训练读取 `art/icons/`（合成卡片）与 `exams/battle_cards/`（真实卡片：测试集，以及合成卡片后面的战场背景），见[数据格式](#%E6%95%B0%E6%8D%AE%E6%A0%BC%E5%BC%8F)。训练只需要 `art/icons/`；没有 `exams/battle_cards/` 时改用合成卡片测试，没有 `exams/battle_cards/frames/` 时合成背景改为噪声。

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

## 单位图标检测器

检测器的输入是整张画面，输出画面上每个单位图片的框，各附单位（与分类器相同的类别与标签对照）与分数，不论游戏把图片画在哪里、画多大：战斗卡片列、军队编辑的卡片与小图、已保存的军队、增援窗口、聊天请求。不必先把图片切出来。它是单阶段、无 anchor 的网络：ResNet18 特征金字塔在 8 x 8 px 的格子上预测每一格是图片中心的可能性、围住它的框与单位。

训练只用合成画面。十张里有六张是战斗画面，按游戏的排法放一列 1 到 14 张合成卡片（卡片间距 120 到 127 px，部队、援军部队、攻城机器、英雄、法术之间留较宽的间隔，卡片列滚动超出画面边缘时卡片被切掉，最后一张后面有空格）。其余是菜单：窗口与面板上排着格状或互相重叠成列的单位小图，宽 44 到 200 px，带着那些画面会加的标记（数量、等级徽章、信息按钮、人口或费用栏），有些变灰或半透明，旁边还有不含单位的诱饵小图与小徽章，代替英雄装备与宠物，一律不框。两种画面的背景战场都取自 `screens/scout/day/`。

测试用训练从不使用的真实画面：`exams/battle_cards/frames/` 里 77 张标注好的战斗画面，是必须持续通过的门槛；以及 `exams/menus/` 里的画面，每个框都标记其图片样式，所以报告会分样式各自计分。

```text
data/coc/exams/menus/
├── labels.json   每张画面：文件、画面种类、村庄，以及各个框（像素坐标、单位英文名称，或不计分的框为 null、样式）
└── frames/       这些画面
```

### 训练

```bash
uv run --no-sync train experiment=unit_icons data.num_workers=24
```

训练速度同样取决于画面的绘制，所以在 CPU 有余裕时尽量多给加载进程。训练结束时会以最佳 checkpoint 在真实画面上测试，该次运行的输出目录会有 `detect_report.json` 与 `detect_review.png`。报告包含 IoU 0.5 的 mAP；找到且单位正确、找到但单位错误、漏掉的图片数；没有单位图片却框出的数量；按画面种类的同样数字，以及按图片样式的正确、错误、漏掉数；各单位的计数；以及每个错误所在的画面与框。检视图把错误最多的画面排最前，裁到其框的范围并画出每个框：绿色正确，红色单位错误（附正确单位），橙色该处没有单位，蓝色碰到画面左右边缘而该处没有标注的框（标注不含被画面切掉的卡片，所以另计而不算错误），洋红色漏掉的图片。

### 评估与推理

```bash
uv run --no-sync evaluate data=unit_icons model=detect trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict data=unit_icons model=detect trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
```

`predict` 读取 `data.predict_dir` 里的每张 PNG、JPEG 或 WebP 画面（省略时读标注好的战斗画面），把每张画上框与单位名称后写到该次运行输出目录的 `predictions/` 下，并把所有框写成 `detections.json`：每张画面的名称、村庄、尺寸与检测结果（画面像素坐标的框、类别索引、key、英文名称与分数），由强到弱排列。画面的村庄取自画面旁的 `worlds.tsv`（不含扩展名的文件名、一个 tab、`day` 或 `night`）；没列出的画面当作 `data.default_world`，未设置时为 `day`。

### 导出

生成 `coc-unit-icons.onnx` 与其标签对照，并检查 ONNX Runtime 与 PyTorch 在每张真实画面上一致：

```bash
uv run --no-sync export data=unit_icons model=detect ckpt_path=/path/to/checkpoint.ckpt input_shape=[1,3,576,1024] output_names=[boxes,scores,class_logits] output_path=/path/to/coc-unit-icons.onnx
```

### 使用检测器

- **输入**：整张画面缩放到 1024x576（双线性，与 Pillow 的 `resize` 相同），以 RGB 除以 255 排成 `(batch, 3, 576, 1024)` 的 float32 张量。其他长宽比的画面直接拉伸到这个尺寸。
- **输出**：`boxes` `(batch, 100, 4)`，`x1, y1, x2, y2` 以画面宽高的比例表示；`scores` `(batch, 100)`，网络认为该处是单位图片中心的把握，由强到弱；`class_logits` `(batch, 100, 144)`，顺序同标签对照。最后一个检测之后的行全为零。
- **解码**：去掉分数为 0 的行；把 `world` 不是画面上那座村庄的类别 logit 设为负无穷大，取 softmax，保留最佳类别与其概率 `p`；检测的最终分数是 `score x p`，低于 0.7 的不是单位图片。不需要 NMS：网络只保留分数高于周围八格的格子，并丢掉与更强的框重叠超过一半（IoU 0.5）的框，所以一张图片只会产生一行。框乘以画面宽高即为像素坐标。

标签对照的 `input` 与 `output` 区段也记载这些数字。

## 村庄检测器

同一个网络也找出主村庄的建筑，并附上等级：buildings manifest 里每一种外观一个类别（所有 `kind: building`、`world: day` 的 `class_id`，游戏版本 19.32.4 共 487 个），涵盖其 `levels` 内的等级，排在 144 个单位类别之后。城墙、陷阱、障碍物、装饰与建筑大师基地的建筑不是类别。

没有任何来源提供真实画面上建筑的位置，所以只用合成画面训练，由[村庄地图几何](#%E6%9D%91%E5%BA%84%E5%9C%B0%E5%9B%BE%E5%87%A0%E4%BD%95)用 `art/buildings/` 的图画出：

- **村庄。** manifest 的 `ground` 图片（偶尔也用 `screens/backgrounds/` 里布局编辑画面的地面），调整色调来代表其他场景，每格随机 24 到 30 px，地图中心落在画面中心附近的任意位置。每个基地有一个等级，各种建筑的数量大约和真实基地一样（一座大本营、最多六座金矿、很少出现隐形电磁塔，因为侦查时看不到），每栋都取该种建筑里最接近这个等级的类别，有些基地则不分等级；城墙也跟着这个等级。四个基地里有三个照玩家的盖法挤在一起：一个大小刚好以真实基地的密度装下所有建筑的方格，四周与中间有城墙，建筑放在里面，墓碑散在建筑之间，挤不进去的放到城墙外。其余的建筑散在 44 格见方内或往中间挤，配上成段与成圈的城墙。样式随机（炮塔方向、填充程度、另一种模式），有的建筑底下垫一块较暗的占地色块，障碍物多半落在外围一圈，装饰到处都有，一律不框。没有陷阱：对手的陷阱是看不见的。建筑周围一格内战斗时不能下兵的地面会变暗，常常是一格一格的棋盘纹，外面围一条细红线；部落城堡上方多半有部落徽章（带等级）和大字描边的部落名称。
- **画面。** 主村庄战斗画面把每张真实战斗与侦查画面共有的 HUD 盖在村庄上，这个 HUD 是从 `screens/scout/day/` 与 `exams/battle_cards/frames/` 的真实主村庄画面中最多 48 张切出来的（各画面之间不变的部分；建筑测试画面不用），写上随机名称与战利品，并像单位检测器一样加上卡片列。被 HUD 或卡片列遮住的建筑，按露出的部分框起来，大半被遮住的建筑是不计入成绩的框。菜单与建筑大师基地画面站在没有建筑的村庄上，所以没有任何未框的建筑会进到网络；不再有真实画面借出战场，`screens/scout/day/` 空出来可以拿来测试。

测试仍用单位测试画面，每张画面只对单位图片计分；也用 `exams/villages/`，只对建筑计分：报告多一个 `building_types`，计数相同，但每个类别换成其建筑，所以等级找错的建筑在这里算对，在主要计数里算错。`styles` 给每种占地大小各自的计数。

```bash
uv run --no-sync train experiment=village
uv run --no-sync evaluate data=village model=detect_village trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict data=village model=detect_village trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
uv run --no-sync export data=village model=detect_village ckpt_path=/path/to/checkpoint.ckpt input_shape=[1,3,576,1024] output_names=[boxes,scores,class_logits] output_path=/path/to/coc-village.onnx
```

`experiment=village_v2a` 与 `experiment=village_v2b` 只从文件训练，不画任何画面：从每次运行在 `model.init_weights` 指定的 checkpoint 权重开始（`null` 则只从 ImageNet backbone 开始），照原样读取 `data.synthetic_dirs` 里的合成集，并按 `pseudo/scout-v1/val/` 上只算建筑的 `val/right`（其标注建筑在分数阈值下被找对的比例）保留 checkpoint。`village_v2b` 另外让 `pseudo/scout-v1/train/` 占每个 batch 的 `real_share`（0.3），两者没有其他差别。没有类别的框在那里什么都不教，既不教有建筑也不教没有。训练画面在加载时加上劣化与色彩抖动，真实画面另外随机放大最多 `real_zoom`（1.25）倍；6 个 loader worker 以低于正常的优先级运行。不读 `exams/` 下的任何文件夹，两者也都不跑测试步骤：exams 照上面用 `evaluate` 评分。

```bash
uv run --no-sync train experiment=village_v2a 'data.synthetic_dirs=[${paths.coc_data_dir}/synthetic/<name>]' model.init_weights=/path/to/checkpoint.ckpt
uv run --no-sync train experiment=village_v2b 'data.synthetic_dirs=[${paths.coc_data_dir}/synthetic/<name>]' model.init_weights=/path/to/checkpoint.ckpt
```

输入与解码都和单位检测器相同，只是每张输出 300 行而不是 100 行（一座满的基地有远超过 100 栋建筑），每行 631 个 logit。标签对照先列单位再列建筑：建筑的条目有 `kind: building`、其 `class_id`、`levels` 与 `footprint`。每个建筑类别都是 `day` 类别，所以在建筑大师基地画面上没有任何一个能胜出。

### 从数据到验证过的模型

整条流程只需要这个 repo 与 `data/coc/`。每一步只读 `data/coc/` 与传给它的 checkpoint 路径，运行结果写在 `logs/<task>/runs/<日期>_<时间>/`（`paths.log_dir`）。

1. **准备 `data/coc/`。** 它被 git 忽略，每台机器自行放入：`art/icons/<游戏版本>/`、`art/buildings/<游戏版本>/` 与 `screens/scout/day/` 来自 `ai_coc dataset icons`、`ai_coc dataset buildings` 与 `ai_coc dataset scout`（见[数据从哪来](#%E6%95%B0%E6%8D%AE%E4%BB%8E%E5%93%AA%E6%9D%A5)）；`exams/` 与 `screens/backgrounds/` 是手动保存的，无法重新生成。放在别处时把 `paths.coc_data_dir` 指过去。

2. **安装** GPU 与 ONNX extras：

    ```bash
    uv sync --extra cu132 --extra onnx --all-groups
    ```

3. **画一组合成集**到 `synthetic/<名称>/`：

    ```bash
    uv run --no-sync synthesize name=village-a count=20000
    ```

4. **用 checkpoint 标注真实画面**到 `pseudo/<名称>/train/` 与 `pseudo/<名称>/val/`：最终分数 0.7 以上的建筑检测成为标注；其他最终分数或中心分数 0.3 以上的检测，以及卡片行 `[0, 728, 1600, 900]`，成为不计分的框；同时是 exam 的画面会被拒绝。第一个 checkpoint 来自训练时边画画面的 `train experiment=village`。

    ```bash
    uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=scout-v1 'frames=${paths.coc_data_dir}/screens/scout/day/*.png'
    ```

5. **训练** `village_v2a`（只有合成画面）或 `village_v2b`（再加上标注过的真实画面）。两者都跑完 8 个 epoch，写出 `checkpoints/epoch_<n>.ckpt`（在 `pseudo/scout-v1/val/` 上 `val/right` 最好的 epoch）与 `checkpoints/last.ckpt`。验证标注就是标注用 checkpoint 自己有把握的检测，所以那个 checkpoint 在 `val/right` 上约为 1.0，它漏掉的建筑在那里不算分，只有 exams 看得到：

    ```bash
    uv run --no-sync train experiment=village_v2b 'data.synthetic_dirs=[${paths.coc_data_dir}/synthetic/village-a]' model.init_weights=/path/to/checkpoint.ckpt
    ```

6. **为 exams 评分**（`exams/battle_cards/`、`exams/menus/`、`exams/villages/`），前面任何一步都不读它们。运行会写出 `detect_report.json`（在 `model.score_threshold`（0.7）下的计数，分类别、分占地大小、也分建筑种类）与 `detect_review.png`；加上 `model.score_threshold=0.3` 则改在 0.3 计数：

    ```bash
    uv run --no-sync evaluate data=village model=detect_village trainer=gpu ckpt_path=/path/to/checkpoints/epoch_005.ckpt
    ```

7. **导出** ONNX，标签对照写在旁边的 `<名称>.labels.json`：

    ```bash
    uv run --no-sync export data=village model=detect_village ckpt_path=/path/to/checkpoints/epoch_005.ckpt input_shape=[1,3,576,1024] output_names=[boxes,scores,class_logits] output_path=/path/to/coc-village.onnx
    ```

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
