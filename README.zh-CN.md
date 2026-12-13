<div align="center" markdown="1">

# CoC Vision

[![PyPI version](https://img.shields.io/pypi/v/coc-vision.svg)](https://pypi.org/project/coc-vision/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/coc-vision) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/coc-vision/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/coc-vision/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/coc-vision.svg)](https://github.com/Mai0313/coc-vision/graphs/contributors)

</div>

为 [Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 打造的《部落冲突》视觉模型：同时识别单位图片、主村庄建筑、顶端气泡与建筑大师基地建筑（附等级）的双世界检测器，以及场地分割模型，以 PyTorch Lightning + Hydra 训练、以 `uv` 管理。项目由 [Mai0313/lightning-hydra-template](https://github.com/Mai0313/lightning-hydra-template) 创建，保留其 MNIST 示例作为模板的端到端检查。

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

模型训练与测试用的一切都放在同一个文件夹 `data/coc/`，这个仓库不读它以外的任何路径。这个文件夹（见下）加上导出的模型（ONNX 档与其标签档）就是与游戏工具之间的全部接口：产生端把文件夹填好，训练好的模型再以 ONNX 交回去。[Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) 是这个格式的一个产生端；任何写出同样文件夹与 manifest 的东西都行。这些数据是游戏本身的美术与画面，所以 `data/` 底下的任何东西都不会被提交。

```text
data/coc/
├── raw/                                     游戏给的原始数据，不编辑
│   ├── art/
│   │   ├── icons/<游戏版本>/                卡片图，每个单位一张透明 PNG
│   │   ├── buildings/<游戏版本>/            每栋建筑、城墙、陷阱、障碍物与装饰在村庄地图上的图
│   │   └── bubbles/<游戏版本>/              顶端采集器、升级、通知与对话框气泡图标
│   ├── screens/<YYYYMMDD>_<来源>_<内容>/    一批真实画面，未标注
│   ├── lattice/*.json                         真实画面的可选晶格拟合结果
│   └── backgrounds/                         空村庄画面
├── synthetic/<YYYYMMDD>_<名称>_<数量>/      一组合成画面，由本 repo 画出
├── labels/<YYYYMMDD>_<来源>_<标注者>/       raw 画面的标注，以及训练与验证清单
└── eval/                                    测试集，冻结不动
    ├── battle_cards/                        真实战斗卡片与其标注
    ├── field/                               场地分割用的已标注真实主村庄画面
    ├── menus/                               测试检测器用的标注画面
    └── villages/                            测试建筑类别用的标注村庄画面
```

依数据的命运分成四个文件夹。`raw/` 是游戏给的原始数据：美术切自游戏本身的文件，可以重新产生；画面无法重新取得，请自行备份。`synthetic/` 放本 repo 用 `raw/` 画出的合成画面组，每组都记下怎么重画一次，所以可以重画。`labels/` 放用训练好的 checkpoint 对 `raw/screens/` 做的标注，以及把它们分成训练与验证画面的清单，不拷贝任何图片。`eval/` 是测试集：有标注的真实画面，由人工或 agent 标注。它从不用来训练或选 checkpoint，无法重新产生，只在明确决定时才会变动，请自行备份。

`raw/screens/`、`synthetic/` 与 `labels/` 底下的文件夹命名为 `<YYYYMMDD>_<来源>_<内容>`：创建的日期、从哪来（`scout`、`village`）、内容是什么（`farming`、`armies`、`pseudo-v1`、`20k`）。数据集版本一旦指名某个文件夹，里面就不再变动：新数据是新文件夹加一个新的数据集文件（见[数据集版本](#%E6%95%B0%E6%8D%AE%E9%9B%86%E7%89%88%E6%9C%AC)）。

`paths.coc_data_dir` 可以整个搬走。每台机器在 `configs/local/default.yaml`（git 会忽略）设置一次，或单次运行传入：

```yaml
# @package _global_
paths:
  coc_data_dir: D:/coc-data
```

每个 manifest 里的图片路径都相对于该 manifest 所在的文件夹。`world` 是 `day`（主村庄）或 `night`（建筑大师基地）。数据设置档把 `icons_dir` 指向版本文件夹（`raw/art/icons/19.32.4`）；游戏更新后重新产生文件夹，并改掉该版本。

### `raw/art/icons/<游戏版本>/`

```text
raw/art/icons/19.32.4/
├── manifest.json
├── overview.png      所有图标拼在一张图上
├── day/{troops,super_troops,spells,siege_machines,heroes,event}/<Name>.png
└── night/{troops,heroes}/<Name>.png
```

`manifest.json` 有 `game_version` 与 `icons`，每张图一笔（19.32.4 共 152 笔）：`file`、`world`、`kind`（`troops`、`super_troops`、`spells`、`siege_machines`、`heroes` 或 `event`）、`ability`（英雄的技能图标为 true，与其英雄共用一个类别）、`name`、`en` 与 `zh`（游戏数据表里的名称）、`data_id` 与 `export`（游戏自己给这张图的名称）。类别就是单位，英雄与其技能图标算一个：共 144 个。

### `raw/art/buildings/<游戏版本>/`

```text
raw/art/buildings/19.32.4/
├── manifest.json
├── overview.png      每个类别一张图
└── day|night/<kind>/<Name>/<class_id>__<variant>.png
```

每栋建筑在村庄地图上画出的透明 PNG，采游戏自己的比例（19.32.4 共 4,897 张）。`manifest.json` 有 `game_version`、`tile_units`（一格地图占多少图片像素：56）与 `images`，每张图一笔：`file`、`world`、`kind`（`building`、`wall`、`trap`、`obstacle`、`decoration` 或 `ground`，最后一种是村庄的草地与地板，属于背景）、`name`、`en`、`zh`（游戏没命名时为 null）、`data_id`（同样可为 null）、`class_id`、`levels`（外观相同的第一与最后等级）、`variant`、`footprint`（以格数计的 `[宽, 高]`，`decoration` 与 `ground` 为 null）、`anchor`（`[x, y]`，图片中其占地后方角落所在的像素；见[村庄地图几何](#%E6%9D%91%E5%BA%84%E5%9C%B0%E5%9B%BE%E5%87%A0%E4%BD%95)）与 `export`。

`variant` 为 `base` 表示一般图片。会瞄准的防御建筑有 `turret00` 到 `turret15`（16 个方向），有第二种模式的另有 `alt_base` 与 `alt_turret00` 到 `alt_turret15`；矿场与保存器有 `empty`、`half` 与 `full`；城墙件为 `post`、`link1` 到 `link3` 与 `corner*`。[村庄检测器](#%E6%9D%91%E5%BA%84%E6%A3%80%E6%B5%8B%E5%99%A8)的合成村庄画面就是用这个文件夹画的。

### `raw/art/bubbles/<游戏版本>/`

从游戏 UI 图集切出的顶端气泡与遮挡精灵（19.32.4 版 `manifest.json` 共 48 张：28 个可训练 `bubble` 类别涵盖资源采集器、储金/水库、部落宝库、建筑工人/实验室状态、商人、船只与通知图标，外加 20 个不计分 `event` / `bar` / `text_bubble` 遮挡覆盖层）。`village_v6` 合图时会将这些气泡附着到对应建筑、船只锚点或随机地面杂物上，并施加缩放与屏幕抖动。

### `raw/screens/<YYYYMMDD>_<来源>_<内容>/`

对手主村庄的未标注 1600 x 900 PNG 画面，一个文件一张，每批 `ai_coc dataset scout` 搜集的画面一个文件夹。检测器的合成画面从这些文件夹借战场与 HUD，`pseudo_label` 也标注它们。文件夹里可以放一份记录侦查时带的军队的文件：

- `army.json`：整批都是同一支军队，`{"units": {名称: 数量}, "siege": 名称, "spells": {名称: 数量}}`，用游戏的英文名称。
- `armies.json`：整批轮流用好几支军队，`{"heroes": [名称], "armies": {"a1": {units, siege, spells}, ...}}`，军队标签 `a1` 到 `a9` 就是每个文件名里 `pseudo2-` 后面的那一段。

目前的文件夹：

| 文件夹                   | 画面数 | 内容                                                                                                                                       |
| ------------------------ | ------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `20261129_scout_tests`   | 18     | 最初的侦查测试（`scout-check`、`scout-floor`、`scout-move-check`、`leave-check`）                                                          |
| `20261130_scout_farming` | 500    | 农场军队（Dragons Squad 3、Balloon Squad 6、Archer 1、Sky Wagon、Rage Spell 4、Freeze Spell 3），由 `labels/20261201_scout_pseudo-v1` 标注 |
| `20261201_scout_farming` | 164    | 同一支农场军队                                                                                                                             |
| `20261201_scout_armies`  | 1,337  | 九支军队 `a1` 到 `a9`，每支都带四位英雄                                                                                                    |

### `raw/backgrounds/`

空主村庄的整张 1600 x 900 PNG 画面：没有建筑、没有军队。`empty-base-edit-as-left.png` 是画着格线的布局编辑器，也是下面 26.0 px 格宽的量测画面；村庄检测器把它的地板（编辑器按钮之间、托盘上方）铺在部分合成村庄底下，这里的其他文件都不读。

### `eval/battle_cards/`

```text
eval/battle_cards/
├── cards.json   [{card, frame, box, world, centre, ...}]
├── truth.json   {卡片 id: 单位的英文名称}
├── cards/       <卡片 id>.png，卡片裁切图（112 x 153）
└── frames/      <frame>.png，卡片所取自的 1600 x 900 战斗画面
```

`box` 是战斗画面像素中的 `[x1, y1, x2, y2]`，`centre` 是卡片中心的 x。这些画面是检测器必须通过的测试。选用的 `frames/worlds.tsv` 指定画面的村庄（不含扩展名的文件名、一个 tab、`day` 或 `night`）；没列出的画面视为 `day`。

### `eval/menus/`

```text
eval/menus/
├── labels.json   {"screens": [{file, screen, world, boxes: [{box, unit, style}]}]}
└── frames/       画面
```

`screen` 是画面种类（`army`、`donate` 等），`box` 是像素中的 `[x1, y1, x2, y2]`，`unit` 是单位的英文名称，或 null 表示不计分的框，`style` 是图片的画法。

### `eval/villages/`

与 `eval/menus/` 相同的格式，用于不同村庄的真实主村庄战斗或侦查画面，每栋建筑都框起来。`unit` 放建筑在建筑 manifest 里的 `class_id`（如 `Cannon_13`），或 null 表示被遮得太多、不对检测器计分的建筑；`screen` 是 `village`，`style` 是占地大小（`2x2`、`3x3` 或 `4x4`）。框涵盖建筑图片露出的部分，被 HUD 或卡片列遮住处会被裁掉。城墙、陷阱、障碍物与装饰不框。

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

已复核的第一、二阶段夜世界开局（`eval/night/`）与自家时光钟塔样本（`eval/night_own/`）可通过 `uv run --no-sync python -m scripts.prepare_night_benchmark` 合并至 `eval/night_benchmark/`，供 `evaluate` 搭配 `data.building_exams_dir=data/coc/eval/night_benchmark` 计分。

### `synthetic/<YYYYMMDD>_<名称>_<数量>/`

```text
synthetic/20261201_village_20k/
├── set.json      这一组怎么画的
├── labels.json   每张画面的框，格式同 eval/*/labels.json
├── hud.png       盖在日间战斗画面上的 HUD
└── frames/       <index>.jpg，1024 x 576
```

由 `synthesize` 一次写出的一组合成画面，种类与比例与[村庄检测器](#%E6%9D%91%E5%BA%84%E6%A3%80%E6%B5%8B%E5%99%A8)训练时即时画的一致：框好建筑的村庄上叠卡片列的日间战斗画面、菜单画面与建筑大师基地画面，各等级的建筑都有。画面干净、为网络的输入大小、以 `quality`（默认 92）存成 JPEG：训练会加上的模糊、杂讯与压缩不在里面。

`labels.json` 的 `screens` 与 `eval/*/labels.json` 一样：`file` 在 `frames/` 底下、`screen`（`battle` 或 `menu`）、`world` 与 `boxes`，另加每张画面的 `index`。框有画面像素中的 `box`、`unit`（单位的英文名称或建筑的 `class_id`，被遮得太多、不对检测器计分的建筑为 null）、`key`（类别在标签档里的 key，同样可为 null）与 `style`（单位图片为 `battle` 或 `tile`，建筑为占地大小，null 的框为 `building`）。

`set.json` 记下 `seed`、`count`、`image_size`、`quality`、画这组时用的数据设置（路径相对于 `data/coc/`，维持画的当时的样子）、HUD 切自哪些画面、依序的类别 key 与 commit。第 `i` 张画面只由 seed 与 `i` 画出，HUD 只切一次存成 `hud.png`，所以中断的运行会从停下处接续，较大的 `count` 会补画缺的画面，同样的 commit 与设置画出同样的一组；用其他设置写进同一个文件夹会被拒绝。

```bash
uv run --no-sync synthesize name=20261201_village_2k count=2000              # 6 个低于一般优先权的 worker 行程
uv run --no-sync synthesize name=20261201_village_20k count=20000 workers=12  # 12 个 worker；在中断的组上再跑一次会接续
```

### `labels/<YYYYMMDD>_<来源>_<标注者>/`

```text
labels/20261201_scout_pseudo-v1/
├── pseudo.json   标注时用的 checkpoint、门槛、区域与画面 glob
├── labels.json   {"screens": [...]}，所有标注过的画面，格式同 eval/villages/
├── train.txt     要训练的画面，每行一个 `file`
└── val.txt       用来选 checkpoint 的画面
```

由 `pseudo_label` 用检测器 checkpoint 标注的真实日间村庄画面。每张画面的 `file` 是相对于 `data/coc/` 的路径（如 `raw/screens/20261130_scout_farming/<name>.png`），清单用同样的路径称呼画面，所以图片留在 `raw/`，不会被拷贝。最终分数达 `keep_score`（0.7）的建筑检测成为带 `class_id` 与 `key` 的框；其他最终分数或中心分数达 `ignore_score`（0.3）的检测（包含单位图片）成为 `unit` 与 `key` 为 null、`style` 为 `ignore` 的框，每个 `ignore_regions`（默认为卡片列 `[0, 728, 1600, 900]`，每张侦查画面上都会显示侦查者自己的军队）也是。加上 `army=true` 则改读画面文件夹里的 `armies.json` 或 `army.json`，把卡片列里非边缘的战斗卡片标上已知单位类别，不再忽略卡片列。每个框另带该检测的 `score`。依 `seed` 挑出的 `val_count`（50）张画面进 `val.txt`，其余进 `train.txt`。同时在 `eval/` 底下（依文件名或内容）的画面会被拒绝，已存在的文件夹也是。

```bash
uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=20261201_scout_pseudo-v1 'frames=${paths.coc_data_dir}/raw/screens/20261130_scout_farming/*.png'
uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=20261201_armies_pseudo-v2b 'frames=${paths.coc_data_dir}/raw/screens/20261201_scout_armies/*.png' army=true
```

### 数据集版本

`configs/data/dataset/<名称>.yaml` 指定一次训练读的东西：`synthetic_dirs`、训练用真实画面的 `train_lists`，以及用来选 checkpoint 的 `val_lists`。新的数据版本就是在这里加一个新文件，用 `data/dataset=<名称>` 选用；`village_v2.yaml` 是 `village_v2` 训练与验证用的数据（`synthetic/20261201_village_20k` 的 20,000 张画面，加上 `labels/20261201_scout_pseudo-v1` 的 `train.txt` 450 张与 `val.txt` 50 张），`village_v3.yaml` 改用三批 `pseudo-v2b` 侦查标注集（1,801 张训练与 200 张验证画面，军队批附带卡片列单位标注），`village_v4.yaml` 改采 `v3` 重标的同批切分（`pseudo-v3`），`village_v5.yaml` 改采 `v4c` 重标的 `pseudo-v4`（171,129 个标注框），`village_v5_lite.yaml` 使用 `v5` 重标的 `pseudo-v5`（173,464 个标注框），`village_v6.yaml` 结合 `synthetic/20261203_village_v6_20k`（气泡、夜世界杂物、去背精灵）与 `pseudo-v5`，`village_v6_lite.yaml` 在 `synthetic/20261203_village_v6_20k` 上配对 `pseudo-v6`（174,281 个正样本框与 2,282 个忽略框），而 `village_v7.yaml`（由 `village_v7` 与 `village_v7_lite` 共用）结合 `synthetic/20261213_village_v7_day`（17,977 张日间合成画面）与 `synthetic/20261213_village_v7_6k`（6,000 张含夜世界建筑标注的双世界合成画面），搭配 `labels/20261213_night_pseudo_v7a`（527 张真实夜世界开局）与 `pseudo-v6`。只要任何列出的文件、任何合成集，或任何背景、HUD 来源、编辑器地板位于 `eval/` 底下，加载就会被拒绝。

### 数据从哪来

| 文件夹                                                | 产生端                                                                                | 需要                                                                                                                            |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `raw/art/icons/`                                      | `ai_coc dataset icons --dir data/coc/raw/art/icons`                                   | Windows，运行中并已安装游戏的 MuMu Player 12 或 LDPlayer 14（从仿真器读游戏本身的文件）；不碰任何画面、不花任何东西             |
| `raw/art/buildings/`                                  | `ai_coc dataset buildings --dir data/coc/raw/art/buildings`                           | 同上；几分钟                                                                                                                    |
| `raw/art/bubbles/`                                    | `ai_coc dataset bubbles --dir data/coc/raw/art/bubbles`                               | 同上；切出顶端资源/状态气泡与遮挡覆盖层                                                                                         |
| `raw/screens/<YYYYMMDD>_<来源>_<内容>/`               | `ai_coc dataset scout --dir data/coc/raw/screens/<YYYYMMDD>_scout_<内容> --count 100` | 同上，游戏为 1600x900，而且会操作游戏：一个接一个搜索对手，每次搜索都花金币（`--keep-gold` 设置停止的下限）；每一批用新的文件夹 |
| `raw/backgrounds/`                                    | 空村庄的截屏，手动保存                                                                | 无法重新产生                                                                                                                    |
| `eval/battle_cards/`、`eval/menus/`、`eval/villages/` | 由人工或 agent 标注                                                                   | 无法重新产生                                                                                                                    |
| `synthetic/<YYYYMMDD>_<名称>_<数量>/`                 | `uv run --no-sync synthesize name=<名称> count=<数量>`                                | `raw/art/` 与 `raw/screens/`；依其 `set.json` 重画                                                                              |
| `labels/<YYYYMMDD>_<来源>_<标注者>/`                  | `uv run --no-sync pseudo_label ckpt_path=<ckpt> name=<名称>`                          | 训练好的村庄检测器 checkpoint 与 `raw/screens/`                                                                                 |

`icons` 与 `buildings` 会在 `--dir` 里建一个以游戏版本命名的文件夹，同版本再跑一次会取代它。游戏更新后两个都再跑一次；`scout` 与 `eval/` 照常可用。`eval/` 与 `raw/` 底下的画面无法重新产生，请自行备份，手动保存的 `raw/backgrounds/` 也是；`raw/art/` 可以重新产生。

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

## 单位图标检测器

检测器的输入是整张画面，输出画面上每个单位图片的框，各附单位（游戏版本 19.32.4 共 144 类，英雄与其技能图标算同一类）与分数，不论游戏把图片画在哪里、画多大：战斗卡片列、军队编辑的卡片与小图、已保存的军队、增援窗口、聊天请求。不必先把图片切出来。它是单阶段、无 anchor 的网络：特征金字塔在 8 x 8 px 的格子上预测每一格是图片中心的可能性、围住它的框与单位。

训练只用合成画面。十张里有六张是战斗画面，按游戏的排法放一列 1 到 14 张合成卡片（卡片间距 120 到 127 px，部队、援军部队、攻城机器、英雄、法术之间留较宽的间隔，卡片列滚动超出画面边缘时卡片被切掉，最后一张后面有空格）。其余是菜单：窗口与面板上排着格状或互相重叠成列的单位小图，宽 44 到 200 px，带着那些画面会加的标记（数量、等级徽章、信息按钮、人口或费用栏），有些变灰或半透明，旁边还有不含单位的诱饵小图与小徽章，代替英雄装备与宠物，一律不框。两种画面的背景战场都取自 `raw/screens/20261130_scout_farming/`。

测试用训练从不使用的真实画面：`eval/battle_cards/frames/` 里 77 张标注好的战斗画面，是必须持续通过的门槛；以及 `eval/menus/` 里的画面，每个框都标记其图片样式，所以报告会分样式各自计分。

```text
data/coc/eval/menus/
├── labels.json   每张画面：文件、画面种类、村庄，以及各个框（像素坐标、单位英文名称，或不计分的框为 null、样式）
└── frames/       这些画面
```

### 训练

```bash
uv run --no-sync train experiment=unit_icons data.num_workers=24
```

训练速度取决于画面的绘制，所以在 CPU 有余裕时尽量多给加载进程。张数与等级用系统字体绘制（Windows 的 Impact、Arial Black、Arial Bold、Segoe UI Black，或 Linux 上的 DejaVu Sans Bold，都不存在时改用 Pillow 自带字体）。训练结束时会以最佳 checkpoint 在真实画面上测试，该次运行的输出目录会有 `detect_report.json` 与 `detect_review.png`。报告包含 IoU 0.5 的 mAP；找到且单位正确、找到但单位错误、漏掉的图片数；没有单位图片却框出的数量；按画面种类的同样数字，以及按图片样式的正确、错误、漏掉数；各单位的计数；以及每个错误所在的画面与框。检视图把错误最多的画面排最前，裁到其框的范围并画出每个框：绿色正确，红色单位错误（附正确单位），橙色该处没有单位，蓝色碰到画面左右边缘而该处没有标注的框（标注不含被画面切掉的卡片，所以另计而不算错误），洋红色漏掉的图片。

### 评估与推理

```bash
uv run --no-sync evaluate experiment=unit_icons trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict experiment=unit_icons trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
```

`predict` 读取 `data.predict_dir` 里的每张 PNG、JPEG 或 WebP 画面（省略时读标注好的战斗画面），把每张画上框与单位名称后写到该次运行输出目录的 `predictions/` 下，并把所有框写成 `detections.json`：每张画面的名称、村庄、尺寸与检测结果（画面像素坐标的框、类别索引、key、英文名称与分数），由强到弱排列。画面的村庄取自画面旁的 `worlds.tsv`（不含扩展名的文件名、一个 tab、`day` 或 `night`）；没列出的画面当作 `data.default_world`，未设置时为 `day`。

### 导出

生成 `coc-unit-icons.onnx` 与其标签对照，并检查 ONNX Runtime 与 PyTorch 在每张真实画面上一致（`export` 会自动从实验配置推导 `input_shape` 与 `output_names`）：

```bash
uv run --no-sync export experiment=unit_icons ckpt_path=/path/to/checkpoint.ckpt output_path=/path/to/coc-unit-icons.onnx
```

### 使用检测器

- **输入**：整张画面缩放到 1024x576（双线性，与 Pillow 的 `resize` 相同），以 RGB 除以 255 排成 `(batch, 3, 576, 1024)` 的 float32 张量。其他长宽比的画面直接拉伸到这个尺寸。
- **输出**：`boxes` `(batch, 100, 4)`，`x1, y1, x2, y2` 以画面宽高的比例表示；`scores` `(batch, 100)`，网络认为该处是单位图片中心的把握，由强到弱；`class_logits` `(batch, 100, 144)`，顺序同标签对照。最后一个检测之后的行全为零。
- **解码**：去掉分数为 0 的行；把 `world` 不是画面上那座村庄的类别 logit 设为负无穷大，取 softmax，保留最佳类别与其概率 `p`；检测的最终分数是 `score x p`，低于 0.7 的不是单位图片。不需要 NMS：网络只保留分数高于周围八格的格子，并丢掉与更强的框重叠超过一半（IoU 0.5）的框，所以一张图片只会产生一行。框乘以画面宽高即为像素坐标。

标签对照的 `input` 与 `output` 区段也记载这些数字。

## 村庄检测器

同一个网络也找出主村庄的建筑，并附上等级（所有 `kind: building`、`world: day` 的 `class_id`，19.32.4 版共 487 个，排在 144 个单位类别之后），在 `village_v6` 新增 28 个顶端气泡类别（共 659 类），并在 `village_v7` / `village_v7_lite` 接续附加 246 个建筑大师基地建筑类别（`data.night_buildings=true`、`world: night`，共 905 类，原有 `0..658` 索引不变）。城墙、陷阱、障碍物与装饰不是类别；`village_v6` 下的建筑大师基地战斗画面以不计分的夜世界建筑、城墙与地表纹理（`world: night`、`label: -2`）抑制误报，而 `village_v7` 则在两种缩放倍率与两阶段开局下完整标注夜世界建筑。

没有任何来源提供真实画面上建筑的位置，所以只用合成画面训练，由[村庄地图几何](#%E6%9D%91%E5%BA%84%E5%9C%B0%E5%9B%BE%E5%87%A0%E4%BD%95)用 `raw/art/buildings/` 的图画出：

- **村庄。** manifest 的 `ground` 图片（偶尔也用 `raw/backgrounds/` 里布局编辑画面的地面），调整色调来代表其他场景，每格随机 24 到 30 px，地图中心落在画面中心附近的任意位置。每个基地有一个等级，各种建筑的数量大约和真实基地一样（一座大本营、最多六座金矿、很少出现隐形电磁塔，因为侦查时看不到），每栋都取该种建筑里最接近这个等级的类别，有些基地则不分等级；城墙也跟着这个等级。四个基地里有三个照玩家的盖法挤在一起：一个大小刚好以真实基地的密度装下所有建筑的方格，四周与中间有城墙，建筑放在里面，墓碑散在建筑之间，挤不进去的放到城墙外。其余的建筑散在 44 格见方内或往中间挤，配上成段与成圈的城墙。样式随机（炮塔方向、填充程度、另一种模式），合图前会移除加法发光黑框底色，有的建筑底下垫一块较暗的占地色块，障碍物多半落在外围一圈，装饰到处都有，一律不框。没有陷阱：对手的陷阱是看不见的。建筑周围一格内战斗时不能下兵的地面会变暗，常常是一格一格的棋盘纹，外面围一条细红线；部落城堡上方多半有部落徽章（带等级）和大字描边的部落名称。
- **画面。** 主村庄战斗画面把每张真实战斗与侦查画面共有的 HUD 盖在村庄上，这个 HUD 是从 `raw/screens/` 的真实主村庄画面中最多 48 张切出来的（各画面之间不变的部分；建筑测试画面不用），写上随机名称与战利品，并像单位检测器一样加上卡片列。被 HUD 或卡片列遮住的建筑，按露出的部分框起来，大半被遮住的建筑是不计入成绩的框。菜单与建筑大师基地画面在 `village_v6` 下改铺不计分的夜世界建筑与地面杂物；不再有真实画面借出战场，`raw/screens/` 底下的画面空出来可以拿来测试。

测试仍用单位测试画面，每张画面只对单位图片计分；也用 `eval/villages/`，只对建筑计分：报告多一个 `building_types`，计数相同，但每个类别换成其建筑，所以等级找错的建筑在这里算对，在主要计数里算错。`styles` 给每种占地大小各自的计数。

```bash
uv run --no-sync train experiment=village_v7
uv run --no-sync evaluate experiment=village_v7 trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict experiment=village_v7 trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
uv run --no-sync export experiment=village_v7 ckpt_path=/path/to/checkpoint.ckpt output_path=/path/to/coc-village.onnx
```

每一代的完整配置集中在 `configs/experiment/village_v*.yaml`，而 `configs/model/` 只保留任务基础文件（`mnist`、`unit_icons`、`village`）。`village_v1` 只用合成画面训练；`village_v2` 至 `village_v7_lite` 改从合成集与伪标注真实画面读文件训练（配置位于 `configs/data/dataset/village_v*.yaml`，每个 batch 混入真实画面，`village_v5` 至 `village_v7_lite` 为 `real_share=0.45`，其余为 `0.3`，由 2 个 loader worker 做最多 `real_zoom` 1.25 倍缩放，再于 GPU 上以 `data.gpu_augment=true` 执行批量画面劣化与色彩抖动），不读取 `eval/`，只依验证清单上建筑的 `val/right` 挑选 checkpoint。目前旗舰 `village_v7`（`mobilenetv4_conv_medium`、`width=160`、16 个 epoch）与高帧率 `village_v7_lite`（`mobilenetv4_conv_small`、`width=128`、12 个 epoch）共用 `configs/data/dataset/village_v7.yaml`，涵盖全部 905 个双世界类别（`data.night_buildings=true`），并保留可选的教师软蒸馏（`model.teacher_ckpt`、`model.distill_weight`、`model.distill_temp`）。

```bash
uv run --no-sync train experiment=village_v6                                                # 659 类日间旗舰（气泡 + 夜世界杂物，width=160）
uv run --no-sync train experiment=village_v6_lite                                           # 659 类日间高帧率 Lite 规格于 pseudo-v6
uv run --no-sync train experiment=village_v7                                                # 905 类双世界旗舰（主村庄 + 夜世界，width=160）
uv run --no-sync train experiment=village_v7_lite                                           # 905 类双世界高帧率 Lite 规格
```

输入与解码都和单位检测器相同，只是每张输出 300 行而不是 100 行（一座满的基地有远超过 100 栋建筑），`village_v7` / `village_v7_lite` 每行输出 905 个 logit（`village_v6` / `village_v6_lite` 为 659 个，`village_v1`–`village_v5_lite` 为 631 个）。标签对照依次列出单位（`0..143`）、主村庄建筑（`144..630`、`world: day`）、顶端气泡（`631..658`，按村庄展开为 `world: day` 与 `world: night` 条目）与建筑大师基地建筑（`659..904`、`world: night`），解码时通过 `world` 掩码即可干净区分日夜两座村庄的建筑类别。

### 从数据到验证过的模型

整条流程只需要这个 repo 与 `data/coc/`。每一步只读 `data/coc/` 与传给它的 checkpoint 路径，运行结果写在 `logs/<task>/runs/<日期>_<时间>/`（`paths.log_dir`）。

1. **准备 `data/coc/`。** 它被 git 忽略，每台机器自行放入：`raw/art/icons/<游戏版本>/`、`raw/art/buildings/<游戏版本>/` 与每批侦查一个日期文件夹的 `raw/screens/` 来自 `ai_coc dataset icons`、`ai_coc dataset buildings` 与 `ai_coc dataset scout`（见[数据从哪来](#%E6%95%B0%E6%8D%AE%E4%BB%8E%E5%93%AA%E6%9D%A5)）；`eval/` 与 `raw/backgrounds/` 是手动保存的，无法重新产生。放在别处时把 `paths.coc_data_dir` 指过去。

2. **安装** GPU 与 ONNX extras：

    ```bash
    uv sync --extra cu132 --extra onnx --all-groups
    ```

3. **画一组合成集**到 `synthetic/<YYYYMMDD>_<名称>_<数量>/`：

    ```bash
    uv run --no-sync synthesize name=20261201_village_20k count=20000
    ```

4. **用 checkpoint 标注真实画面**到 `labels/<YYYYMMDD>_<来源>_<标注者>/`，由 `train.txt` 与 `val.txt` 列出两部分的画面：最终分数 0.7 以上的建筑检测成为标注；其他最终分数或中心分数 0.3 以上的检测，以及卡片列 `[0, 728, 1600, 900]`，成为不计分的框（文件夹带有 `army.json` / `armies.json` 时可加 `army=true` 改为标注卡片列里非边缘的单位）；同时是测试画面的画面会被拒绝。执行时传入对应标注用 checkpoint 的 `experiment=village_v*`：

    ```bash
    uv run --no-sync pseudo_label experiment=village_v5 ckpt_path=/path/to/checkpoint.ckpt name=20261202_scout_pseudo-v5 'frames=${paths.coc_data_dir}/raw/screens/20261201_scout_armies/*.png' army=true
    ```

5. 在 `configs/data/dataset/<名称>.yaml` **指定数据**（合成集、训练清单与验证清单），例如 `village_v5.yaml`，然后在上面**训练**对应的 `experiment=village_v*`（换代一律从 `model.init_weights=null` 从头训练）。验证标注就是标注用 checkpoint 自己有把握的检测，所以只有在测试集上看得出突破：

    ```bash
    uv run --no-sync train experiment=village_v5
    ```

6. **为测试集评分**（`eval/battle_cards/`、`eval/menus/`、`eval/villages/`），前面任何一步都不读它们。运行会写出 `detect_report.json`（在 `model.score_threshold`（0.7）下的计数，分类别、分占地大小、也分建筑种类）与 `detect_review.png`；加上 `model.score_threshold=0.3` 则改在 0.3 计数：

    ```bash
    uv run --no-sync evaluate experiment=village_v5 trainer=gpu ckpt_path=/path/to/checkpoints/epoch_007.ckpt
    ```

7. **导出** ONNX，标签对照写在旁边的 `<名称>.labels.json`：

    ```bash
    uv run --no-sync export experiment=village_v5 ckpt_path=/path/to/checkpoints/epoch_007.ckpt output_path=/path/to/coc-village.onnx
    ```

## 可部署场地分割

独立的主村庄密集分割流程（`FieldNet` + `FieldLitModule`）在 stride 2（`576 x 1024` 输入对应 `288 x 512` 输出）预测 3 个通道：`playable`（50x50 菱形战场）、`no_deploy`（红线与向外扩张 1 格的不可下兵格）与 `wall`（精确 `1x1` 城墙格占地）。真值与伪标注掩码以 RGB PNG 存储，每通道数值为 `{0, 128, 255}`（`0` 负例、`128` 忽略、`255` 正例），搭配 `labels.json` 与可选的 `train.txt` / `val.txt` 清单。

- **准备真实晶格标注与冻结测试集**：从 `raw/lattice/*.json` 生成 `eval/field/` 与 `labels/20261207_field_lattice_v1/`：

    ```bash
    uv run --no-sync prepare_field_labels
    ```

- **绘制合成场地数据**（含随机城墙隔间、红线开关变化、深色石板/水底草地多样性与条件式 HUD 按钮掩码处理）：

    ```bash
    uv run --no-sync synthesize_field name=20261208_field_v3_15k count=15000
    ```

- **对真实日间画面生成伪标注**：使用双向水平翻转 TTA、几何边界钳制（`no_deploy` 在 `[2, 48]` 外或 `y >= 727`、`wall` 在 `[3, 47]` 外或 `y >= 727` 一律设为 `0`）、启用 HUD 按钮掩码钳制（`clamp_hud_buttons=true`）与等距红线伪空洞闭合（`close_false_holes=true`）：

    ```bash
    uv run --no-sync pseudo_label_field experiment=field_v2 ckpt_path=/path/to/checkpoint.ckpt name=20261208_field_pseudo_v3
    ```

- **训练、评估、推理与导出**（`field_v3` 旗舰 `mobilenetv4_conv_medium` 与 `field_v3_lite` 高帧率 `mobilenetv4_conv_small`）：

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

第一通道仅涵盖 34x34 内场地，外围可下兵边界尚未完成实机验证；夜世界 checkpoint 需搭配对应的 `field_night_v1` 实验配置使用。另两个通道由合成布局与训练集的精灵比对学习；真实画面的不可下兵参考来自已标注建筑与城墙占地向外扩张一格的结果，因此其分数衡量与该几何规则的一致度。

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
