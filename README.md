<div align="center" markdown="1">

# CoC Vision

[![PyPI version](https://img.shields.io/pypi/v/coc-vision.svg)](https://pypi.org/project/coc-vision/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/coc-vision/actions/workflows/code-quality-check.yml) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Mai0313/coc-vision) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/coc-vision/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/coc-vision/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/coc-vision.svg)](https://github.com/Mai0313/coc-vision/graphs/contributors)

</div>

Clash of Clans vision models for [Mai0313/ai_coc](https://github.com/Mai0313/ai_coc): a dual-world detector of unit pictures, home village buildings, overhead bubbles, and builder base buildings with their levels, plus field segmentation models, trained with PyTorch Lightning + Hydra and managed with `uv`. Built from [Mai0313/lightning-hydra-template](https://github.com/Mai0313/lightning-hydra-template), whose MNIST example stays as the template's end-to-end check.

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

## Data Format

Everything the models train and test on lives in one folder, `data/coc/`, and this repository reads nothing outside it. The folder (below) and the exported model, an ONNX file plus its label map, are the whole interface to the game tool: a producer fills the folders, and the trained model goes back as ONNX. [Mai0313/ai_coc](https://github.com/Mai0313/ai_coc) is one producer of this format; anything that writes the same folders and manifests works. The data is the game's own art and screens, so nothing under `data/` is ever committed.

```text
data/coc/
├── raw/                                     what the game gave us, never edited
│   ├── art/
│   │   ├── icons/<game version>/            card pictures, one transparent PNG per unit
│   │   ├── buildings/<game version>/        village-map pictures of every building, wall, trap, obstacle and decoration
│   │   └── bubbles/<game version>/          overhead collector, upgrade, notice and text bubbles
│   ├── screens/<YYYYMMDD>_<source>_<content>/   one batch of real screens, unlabelled
│   ├── lattice/*.json                         optional lattice fits for real screens
│   └── backgrounds/                         empty-village screens
├── synthetic/<YYYYMMDD>_<name>_<count>/     one synthetic screen set, drawn by this repository
├── labels/<YYYYMMDD>_<source>_<labeler>/    labels of raw screens, and the train and val lists
└── eval/                                    the test set, frozen
    ├── battle_cards/                        real battle cards with their labels
    ├── field/                               labelled real day frames for field segmentation
    ├── menus/                               labelled screens for testing the detector
    └── villages/                            labelled village screens for testing the building classes
```

Four folders, by what happens to the data. `raw/` is what the game gave us: the art is cut from the game's own files and can be regenerated, the screens cannot be recreated, so back them up. `synthetic/` holds screen sets this repository drew from `raw/`; each records how to draw it again, so a set can be redrawn. `labels/` holds the labels of `raw/screens/` made by a trained checkpoint, with the lists that split them into training and validation screens; no picture is copied into it. `eval/` is the test set: real screens with labels made by hand or by an agent. It is never trained on or used to choose a checkpoint, it cannot be regenerated, and it only changes by an explicit decision, so back it up.

A folder under `raw/screens/`, `synthetic/` or `labels/` is named `<YYYYMMDD>_<source>_<content>`: the day it was made, where it came from (`scout`, `village`) and what it holds (`farming`, `armies`, `pseudo-v1`, `20k`). Once a dataset version names a folder, nothing in it changes: new data is a new folder and a new dataset file (see [Dataset versions](#dataset-versions)).

`paths.coc_data_dir` relocates the whole folder. Set it once per machine in `configs/local/default.yaml` (ignored by git), or pass it for one run:

```yaml
# @package _global_
paths:
  coc_data_dir: D:/coc-data
```

Picture paths in every manifest are relative to the folder holding that manifest. `world` is `day` (home village) or `night` (builder base). The data configs point `icons_dir` at the version folder (`raw/art/icons/19.32.4`); after a game update, regenerate the folder and change that version.

### `raw/art/icons/<game version>/`

```text
raw/art/icons/19.32.4/
├── manifest.json
├── overview.png      every icon on one sheet
├── day/{troops,super_troops,spells,siege_machines,heroes,event}/<Name>.png
└── night/{troops,heroes}/<Name>.png
```

`manifest.json` holds `game_version` and `icons`, one entry per picture (152 for 19.32.4): `file`, `world`, `kind` (`troops`, `super_troops`, `spells`, `siege_machines`, `heroes` or `event`), `ability` (true for a hero's ability icon, which shares its hero's class), `name`, `en` and `zh` (names from the game's tables), `data_id` and `export` (the game's own name for the picture). The classes are the units, a hero and its ability icon counting as one: 144 of them.

### `raw/art/buildings/<game version>/`

```text
raw/art/buildings/19.32.4/
├── manifest.json
├── overview.png      one picture of each class
└── day|night/<kind>/<Name>/<class_id>__<variant>.png
```

Transparent PNGs of every building as the village map draws it, at the game's own scale (4,897 for 19.32.4). `manifest.json` holds `game_version`, `tile_units` (how many picture pixels one map tile spans: 56) and `images`, one entry per picture: `file`, `world`, `kind` (`building`, `wall`, `trap`, `obstacle`, `decoration` or `ground`, the last being the village's grass and floor, a background), `name`, `en`, `zh` (null where the game names nothing), `data_id` (null likewise), `class_id`, `levels` (first and last level that look alike), `variant`, `footprint` (`[width, height]` in tiles, null for `decoration` and `ground`), `anchor` (`[x, y]`, the pixel in the picture where its footprint's back corner sits; see [Village Map Geometry](#village-map-geometry)) and `export`.

`variant` is `base` for the plain picture. A defence that aims has `turret00` to `turret15` (16 directions) and, with a second mode, `alt_base` and `alt_turret00` to `alt_turret15`; a mine or storage has `empty`, `half` and `full`; wall pieces are `post`, `link1` to `link3` and `corner*`. The [village detector](#village-detector) draws its synthetic village screens from this folder.

### `raw/art/bubbles/<game version>/`

Overhead icons and occlusion sprites cut from the game's UI sheets (`manifest.json` lists 48 images for 19.32.4: 28 trainable `bubble` classes covering resource collectors, storages, treasury, builder/lab status, trader, boat, and notice icons, plus 20 unboxed `event` / `bar` / `text_bubble` occlusion overlays). During synthesis, `village_v6` renders these above matching buildings, boat anchors, and random ground clutter with scale and screen jitter.

### `raw/screens/<YYYYMMDD>_<source>_<content>/`

Unlabelled 1600 x 900 PNG screens of opponents' home villages, one file each, one folder per batch `ai_coc dataset scout` collected. The detector's synthetic screens borrow their battlefield and their HUD from these folders, and `pseudo_label` labels them. A folder may carry a record of the army the scout had on every screen of it:

- `army.json` for a batch of one army: `{"units": {name: count}, "siege": name, "spells": {name: count}}`, the game's English names.
- `armies.json` for a batch that cycled through several, `{"heroes": [names], "armies": {"a1": {units, siege, spells}, ...}}`, the army labels `a1` to `a9` being the part of each file name after `pseudo2-`.

The folders so far:

| Folder                   | Screens | What it is                                                                                                                                            |
| ------------------------ | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `20261129_scout_tests`   | 18      | the first scouting checks (`scout-check`, `scout-floor`, `scout-move-check`, `leave-check`)                                                           |
| `20261130_scout_farming` | 500     | the farming army (Dragons Squad 3, Balloon Squad 6, Archer 1, Sky Wagon, Rage Spell 4, Freeze Spell 3), labelled by `labels/20261201_scout_pseudo-v1` |
| `20261201_scout_farming` | 164     | the same farming army                                                                                                                                 |
| `20261201_scout_armies`  | 1,337   | nine armies, `a1` to `a9`, each with the four heroes                                                                                                  |

### `raw/backgrounds/`

Whole 1600 x 900 PNG screens of an empty home village: no buildings, no army. `empty-base-edit-as-left.png` is the layout editor with its tile lines drawn, and the frame the 26.0 px tile size below was measured on; the village detector lays its floor (between the editor's buttons and above its tray) under some synthetic villages and reads no other file here.

### `eval/battle_cards/`

```text
eval/battle_cards/
├── cards.json   [{card, frame, box, world, centre, ...}]
├── truth.json   {card id: the unit's English name}
├── cards/       <card id>.png, the card crops (112 x 153)
└── frames/      <frame>.png, the 1600 x 900 battle screens the cards were cut from
```

`box` is `[x1, y1, x2, y2]` in the battle screen's pixels and `centre` the card's centre x. The frames are the detector's must-pass test. An optional `frames/worlds.tsv` names a screen's village (the file name without its extension, a tab, `day` or `night`); screens it leaves out count as `day`.

### `eval/menus/`

```text
eval/menus/
├── labels.json   {"screens": [{file, screen, world, boxes: [{box, unit, style}]}]}
└── frames/       the screens
```

`screen` is the kind of screen (`army`, `donate` and so on), `box` is `[x1, y1, x2, y2]` in pixels, `unit` the English unit name or null for a box nobody is charged for, and `style` how the picture is drawn.

### `eval/villages/`

The same layout as `eval/menus/`, for real home village battle or scout screens of different villages with every building boxed. `unit` holds the building's `class_id` from the buildings manifest (such as `Cannon_13`), or null for a building too hidden to charge a detector for; `screen` is `village` and `style` the footprint (`2x2`, `3x3` or `4x4`). A box spans what shows of the building's picture, clipped where the HUD or the card row covers it. Walls, traps, obstacles and decorations are not boxed.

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

Reviewed Stage 1 and Stage 2 openings (`eval/night/`) plus targeted own-village Clock Tower screens (`eval/night_own/`) can be combined into `eval/night_benchmark/` via `uv run --no-sync python -m scripts.prepare_night_benchmark` for `evaluate` (`data.building_exams_dir=data/coc/eval/night_benchmark`).

### `synthetic/<YYYYMMDD>_<name>_<count>/`

```text
synthetic/20261201_village_20k/
├── set.json      how the set was drawn
├── labels.json   every screen's boxes, in the format of eval/*/labels.json
├── hud.png       the HUD laid over its day battle screens
└── frames/       <index>.jpg, 1024 x 576
```

A set of synthetic screens written once by `synthesize`, of the kinds and in the proportions the [village detector](#village-detector)'s training draws on the fly: day battle screens over a village with its buildings boxed and the card row, menu screens and builder base screens, buildings at every level. The screens are clean, at the network's input size, JPEG at `quality` (92 by default): the blur, noise and compression training adds are not in them.

`labels.json` lists `screens` as `eval/*/labels.json` does: `file` under `frames/`, `screen` (`battle` or `menu`), `world` and `boxes`, plus each screen's `index`. A box has its `box` in the frame's pixels, `unit` (a unit's English name or a building's `class_id`, null for a building too hidden to charge a detector for), `key` (the class's key in the label map, null likewise) and `style` (`battle` or `tile` for a unit picture, the footprint for a building, `building` for a null box).

`set.json` holds the `seed`, `count`, `image_size`, `quality`, the data settings the set was drawn with (paths relative to `data/coc/`, as they were when it was drawn), the frames the HUD was cut from, the classes' keys in order and the commit. Screen `i` is drawn from the seed and `i` alone and the HUD is cut once into `hud.png`, so a stopped run resumes where it stopped, a larger `count` adds screens, and the same commit and settings draw the same set; a run with other settings into the same folder is refused.

```bash
uv run --no-sync synthesize name=20261201_village_2k count=2000              # 6 worker processes below normal priority
uv run --no-sync synthesize name=20261201_village_20k count=20000 workers=12  # 12 workers; running it again on a stopped set resumes it
```

### `labels/<YYYYMMDD>_<source>_<labeler>/`

```text
labels/20261201_scout_pseudo-v1/
├── pseudo.json   the checkpoint, thresholds, regions and screen glob it was labelled with
├── labels.json   {"screens": [...]}, every labelled screen, in the format of eval/villages/
├── train.txt     the screens to train on, one `file` per line
└── val.txt       the screens for choosing a checkpoint
```

Real day village screens labelled by `pseudo_label` with a detector checkpoint. Each screen's `file` is its path relative to `data/coc/` (such as `raw/screens/20261130_scout_farming/<name>.png`), and a list names screens by the same path, so the pictures stay in `raw/` and are never copied. A building detection whose final score reaches `keep_score` (0.7) is a box with its `class_id` and `key`; any other detection whose final or centre score reaches `ignore_score` (0.3), unit pictures included, is a box with `unit` and `key` null and `style` `ignore`, as is each of `ignore_regions` (by default the card row, `[0, 728, 1600, 900]`, which shows the scout's own army on every scout screen). Passing `army=true` instead reads `armies.json` or `army.json` in the screens' folder and labels the non-edge battle cards in the card row with their known unit classes rather than ignoring the card row. Each box also carries the detection's `score`. `val_count` screens (50) picked by `seed` go to `val.txt`, the rest to `train.txt`. A screen that is also under `eval/`, by file name or by content, is refused, and so is an existing folder.

```bash
uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=20261201_scout_pseudo-v1 'frames=${paths.coc_data_dir}/raw/screens/20261130_scout_farming/*.png'
uv run --no-sync pseudo_label ckpt_path=/path/to/checkpoint.ckpt name=20261201_armies_pseudo-v2b 'frames=${paths.coc_data_dir}/raw/screens/20261201_scout_armies/*.png' army=true
```

### Dataset versions

`configs/data/dataset/<name>.yaml` names what one training run reads: the `synthetic_dirs`, the `train_lists` of real screens trained on and the `val_lists` that choose the checkpoint. A new data version is a new file there, selected with `data/dataset=<name>`; `village_v2.yaml` is the data `village_v2` trained and validated on (the 20,000 screens of `synthetic/20261201_village_20k`, the 450 screens of `train.txt` and the 50 of `val.txt` of `labels/20261201_scout_pseudo-v1`), `village_v3.yaml` uses the three `pseudo-v2b` scout label sets (1,801 training and 200 validation screens, the armies batch carrying its card-row unit labels), `village_v4.yaml` updates those same splits with `v3`'s labels (`pseudo-v3`), `village_v5.yaml` updates them with `v4c`'s labels (`pseudo-v4`, 171,129 labelled boxes), `village_v5_lite.yaml` uses `v5`'s labels (`pseudo-v5`, 173,464 labelled boxes), `village_v6.yaml` pairs `synthetic/20261203_village_v6_20k` (bubbles, Night clutter, cleaned sprite mattes) with `pseudo-v5`, `village_v6_lite.yaml` trains on `synthetic/20261203_village_v6_20k` plus `pseudo-v6` (174,281 labelled / 2,282 ignored boxes), and `village_v7.yaml` (shared by `village_v7` and `village_v7_lite`) combines `synthetic/20261213_village_v7_day` (17,977 day synthetic screens) and `synthetic/20261213_village_v7_6k` (6,000 dual-world screens with labelled builder base buildings) with `labels/20261213_night_pseudo_v7a` (527 real builder base openings) and `pseudo-v6`. Loading refuses any listed file, any synthetic set, and any background, HUD source or editor floor that lies under `eval/`.

### Where it comes from

| Folder                                                | Producer                                                                                 | Needs                                                                                                                                                                                                |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `raw/art/icons/`                                      | `ai_coc dataset icons --dir data/coc/raw/art/icons`                                      | Windows, MuMu Player 12 or LDPlayer 14 running with the game installed (it reads the game's own files off the emulator); touches no screen, spends nothing                                           |
| `raw/art/buildings/`                                  | `ai_coc dataset buildings --dir data/coc/raw/art/buildings`                              | the same; a few minutes                                                                                                                                                                              |
| `raw/art/bubbles/`                                    | `ai_coc dataset bubbles --dir data/coc/raw/art/bubbles`                                  | the same; cuts overhead resource/status bubbles and occlusion overlays                                                                                                                               |
| `raw/screens/<YYYYMMDD>_<source>_<content>/`          | `ai_coc dataset scout --dir data/coc/raw/screens/<YYYYMMDD>_scout_<content> --count 100` | the same, with the game at 1600x900, and it drives the game: it searches opponent after opponent and every search costs gold (`--keep-gold` sets the floor it stops at); a new folder for each batch |
| `raw/backgrounds/`                                    | screenshots of an empty village, kept by hand                                            | cannot be regenerated                                                                                                                                                                                |
| `eval/battle_cards/`, `eval/menus/`, `eval/villages/` | labelled by hand or by an agent                                                          | cannot be regenerated                                                                                                                                                                                |
| `synthetic/<YYYYMMDD>_<name>_<count>/`                | `uv run --no-sync synthesize name=<name> count=<n>`                                      | `raw/art/` and `raw/screens/`; drawn again from its `set.json`                                                                                                                                       |
| `labels/<YYYYMMDD>_<source>_<labeler>/`               | `uv run --no-sync pseudo_label ckpt_path=<ckpt> name=<name>`                             | a trained village detector checkpoint and `raw/screens/`                                                                                                                                             |

`icons` and `buildings` put a folder named for the game version inside `--dir`, and a second run on the same version replaces it. Run both again after a game update; `scout` and `eval/` keep working. `eval/` and the screens under `raw/` cannot be regenerated, so back them up, and `raw/backgrounds/` too, which is kept by hand; `raw/art/` can be regenerated.

## Village Map Geometry

Facts for drawing buildings onto village screens, with where each was measured. Frames are 1600 x 900.

- **Tile lattice.** The map's two directions run at slope 0.75 (`y = ±0.75x`), so a tile is a diamond twice as wide as it is tall. Measured by fitting the tile lines on the empty layout-editor frame, where a slope sweep from 0.70 to 0.80 peaked at 0.75, and again on real battle frames, where a scan on the red deploy line did not move off 0.75.
- **Tile size.** One tile is 26.0 px across on the layout-editor frame, which was confirmed exactly right by eye with the fitted lines drawn on it. On real battle frames it is 25.5 to 27.9 px across: the zoom differs from battle to battle, so the lattice has to be fitted per frame, with no fixed period or origin. A tile is 0.75 of its width tall.
- **Map size.** The map is 50 x 50 tiles. The buildable square is the 44 tiles between lines 3 and 47, measured on real battle frames: on the default scenery the smooth checkered lawn starts exactly on line 3 and ends on line 47, with rough grass in the 3-tile strip outside, and the checkered sceneries show the same 44 tiles.
- **Red deploy line.** The red line runs on tile edges and never further out than lines 2 and 48: a building keeps one tile of no-deploy margin, so a village built to the edge of the 44-tile square puts its outer red runs on lines 2 and 48. Measured on 90 real battle frames: the red stroke's straight pixels lie within 1.5 px of a fitted line (median 91 %).
- **Anchor.** A building picture's `anchor` is the footprint's back (top) corner, x-centred. Evidence: base pads sit 1, 1.5 and 2 tiles below the anchor for 2 x 2, 3 x 3 and 4 x 4 footprints, and the 4 x 4 Town Hall picture's bottom meets its footprint's front corner on a real scout frame.
- **Draw scale.** `px per tile ÷ tile_units`, with `tile_units` from the buildings manifest (56). At 26.0 px per tile that is about 0.46; sprites fitted on a real scout frame came out at 0.465.
- **Where a building sits.** Footprints are 1 x 1 (walls, small traps), 2 x 2, 3 x 3 or 4 x 4 tiles. Draw back to front by the footprint's front corner, inside the 44-tile square.
- **Not measured.** The builder base's camera and map size, and whether a few sprites (Siege Workshop level 1, Bomb Tower level 13) sit off their footprint's centre by up to half a tile in the game too.

## Unit-Icon Detector

The detector takes a whole screen and returns a box around every unit picture on it, each with its unit (144 classes for game version 19.32.4, a hero and its ability icon counting as one) and a score, wherever the game draws the picture and at whatever size: the battle card row, the army editor's cards and tiles, the saved armies, the donation window, chat requests. Nothing has to cut the pictures out first. It is a single-stage, anchor-free network: a feature pyramid predicts, on a grid of 8 x 8 px cells, how likely each cell is a picture's centre, the box around it and the unit.

It trains only on synthetic screens. Six in ten are battle screens with a row of 1 to 14 synthetic cards laid out the way the game lays them out (cards 120 to 127 px apart, a wider gap between troops, clan castle troops, siege machine, heroes and spells, a card cut off where the row scrolls past the edge, empty slots after the last card). The rest are menus: windows and panels with grids or overlapping rows of unit tiles 44 to 200 px wide, carrying the marks those screens add (a count, a level badge, an info button, a housing-space or cost band), some greyed out or faded, beside decoy tiles and small badges with no unit in them, which stand in for hero equipment and pets and are never boxed. The battlefield behind both comes from `raw/screens/20261130_scout_farming/`.

It is tested on real screens it never trains on: the 77 labelled battle screens in `eval/battle_cards/frames/`, the gate it must keep passing, and the screens in `eval/menus/`, each box tagged with its picture's style, so the report gives every style its own numbers.

```text
data/coc/eval/menus/
├── labels.json   each screen: its file, kind of screen, village, and boxes (box in pixels, English unit name or null for a box nobody is charged for, style)
└── frames/       the screens
```

### Train

```bash
uv run --no-sync train experiment=unit_icons data.num_workers=24
```

Drawing the screens sets the pace, so give it as many loader processes as the CPU can spare. Counts and levels are drawn with system fonts (Impact, Arial Black, Arial Bold, Segoe UI Black on Windows, or DejaVu Sans Bold on Linux, falling back to Pillow's own font). Training ends by testing the best checkpoint on the real screens, and the run's output directory then holds `detect_report.json` and `detect_review.png`. The report has mAP at IoU 0.5; how many pictures were found with the right unit, found with the wrong one or missed; the boxes where there is no unit picture; the same per kind of screen and the found, wrong and missed counts per picture style; per-unit counts; and every mistake with its screen and box. The review sheet shows the screens with the most mistakes first, cropped to their boxes, with every box drawn: green right, red wrong unit (with the true one), orange no unit there, blue a box touching the screen's left or right edge where nothing is labelled (labels leave out cards the screen cuts off, so these are counted apart rather than as mistakes), magenta a picture missed.

### Evaluate and predict

```bash
uv run --no-sync evaluate experiment=unit_icons trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict experiment=unit_icons trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
```

`predict` reads every PNG, JPEG or WebP screen in `data.predict_dir` (the labelled battle screens when left out) and writes each one, with its boxes and unit names drawn on it, under `predictions/` in the run's output directory, and all the boxes as `detections.json`: per screen its name, village, size and detections (box in the screen's pixels, class index, key, English name and score), strongest first. A screen's village comes from a `worlds.tsv` beside the screens (the file name without its extension, a tab, `day` or `night`); screens it does not name count as `data.default_world`, `day` unless set.

### Export

Write `coc-unit-icons.onnx` and its label map, and check that ONNX Runtime and PyTorch agree on every real screen (`export` derives `input_shape` and `output_names` from the experiment automatically):

```bash
uv run --no-sync export experiment=unit_icons ckpt_path=/path/to/checkpoint.ckpt output_path=/path/to/coc-unit-icons.onnx
```

### Use the detector

- **Input**: the whole screen resized to 1024x576 (bilinear, the way Pillow's `resize` does it), as RGB divided by 255 in a `(batch, 3, 576, 1024)` float32 tensor. Screens of another aspect ratio are stretched to it.
- **Outputs**: `boxes` `(batch, 100, 4)` as `x1, y1, x2, y2` fractions of the screen's width and height; `scores` `(batch, 100)`, how sure the network is that a unit picture is centred there, strongest first; `class_logits` `(batch, 100, 144)` in the label map's order. Rows past the last detection are all zero.
- **Decoding**: drop the rows whose score is 0; set the logits of the classes whose `world` is not the village on screen to minus infinity, take the softmax, and keep the best class and its probability `p`; a detection's final score is `score x p`, and those under 0.7 are not unit pictures. No NMS is needed: the network keeps only the cells whose score beats their eight neighbours and drops a box that overlaps a stronger one by more than half (IoU 0.5), so a picture yields one row. Multiply the boxes by the screen's width and height for pixels.

The label map's `input` and `output` sections repeat these numbers.

## Village Detector

The same network also finds the home village's buildings, each with its level (487 `kind: building`, `world: day` `class_id` classes for 19.32.4 after the 144 unit classes), adds 28 overhead bubble classes in `village_v6` (659 classes total), and appends 246 builder base building classes (`data.night_buildings=true`, `world: night`) in `village_v7` / `village_v7_lite` (905 classes total, keeping indices `0..658` unchanged). Walls, traps, obstacles and decorations are not classes; under `village_v6` builder base battle screens render unboxed Night buildings, walls and ground textures (`world: night`, `label: -2`) to suppress false positives, while under `village_v7` they render full labelled builder base layouts across both zoom bands and stages.

No source gives where buildings stand on real screens, so it trains only on synthetic ones, drawn by the [Village Map Geometry](#village-map-geometry) from `raw/art/buildings/`:

- **The village.** The manifest's `ground` pictures (and now and then the layout editor's floor from `raw/backgrounds/`), colour-shifted to stand in for other sceneries, at a random 24 to 30 px per tile with the map's centre anywhere near the screen's. A base has a level, and holds about as many of each building type as real bases do (one Town Hall, up to six Gold Mines, rarely a Hidden Tesla, since a scouted village hides them), each at its type's class nearest that level, some bases at any level; its walls follow the level too. Three bases in four are packed the way players build them: a square sized to hold their buildings as densely as real bases do, walls around and across it, the buildings inside, gravestones between them, and what finds no room outside the walls. The rest spread their buildings over the 44-tile square or toward its middle, with wall runs and rings. Variants are random (turret directions, fills, alternate modes) with additive black-matte glow halos stripped before compositing, some buildings stand on a darker footprint patch, obstacles lie mostly in the outer strip and decorations anywhere, none of them boxed. No traps: an opponent's are hidden. The ground within one tile of a building, where a battle forbids deploying, is darkened, often as a checkerboard of its tiles, inside a thin red line, and a Clan Castle mostly carries a clan badge with a level and the clan's name in large outlined letters.
- **The screen.** Day battle screens lay the HUD every real battle and scout screen shares over the village, cut from at most 48 of the real day screens in `raw/screens/` (whatever stays the same across them; the building test screens are left out), write a random name and loot, and add the card row as the unit detector does. A building the HUD or card row covers is boxed by what shows, and one mostly covered is a box nobody is charged for. Menu and builder base screens place unboxed Night clutter rather than home-village buildings under `village_v6`, and with no real screen lending its battlefield any more, `raw/screens/` stays clean for testing.

It is tested on the unit test screens as before, each screen charged only for unit pictures, and on `eval/villages/`, charged only for buildings: the report adds `building_types`, the same counts with each class replaced by its building, so a building found at the wrong level counts as right there and wrong in the main counts. `styles` gives each footprint size its own counts.

```bash
uv run --no-sync train experiment=village_v7
uv run --no-sync evaluate experiment=village_v7 trainer=gpu ckpt_path=/path/to/checkpoint.ckpt
uv run --no-sync predict experiment=village_v7 trainer=gpu ckpt_path=/path/to/checkpoint.ckpt data.predict_dir=/path/to/screens
uv run --no-sync export experiment=village_v7 ckpt_path=/path/to/checkpoint.ckpt output_path=/path/to/coc-village.onnx
```

Each model generation lives cleanly in `configs/experiment/village_v*.yaml` while `configs/model/` keeps only task base configs (`mnist`, `unit_icons`, `village`). `village_v1` trains purely on synthetic screens; `village_v2` through `village_v7_lite` train from written synthetic sets plus pseudo-labelled real screens (`configs/data/dataset/village_v*.yaml`, mixing `real_share` 0.3 of every batch—0.45 in `village_v5` through `village_v7_lite`—with `real_zoom` 1.25 crop on the 2 loader workers and batched capture degradation + colour jitter on GPU via `data.gpu_augment=true`), choosing the checkpoint by building `val/right` without touching `eval/`. Current flagship `village_v7` (`mobilenetv4_conv_medium`, `width=160`, 16 epochs) and high-FPS `village_v7_lite` (`mobilenetv4_conv_small`, `width=128`, 12 epochs) share `configs/data/dataset/village_v7.yaml` and cover all 905 dual-world classes (`data.night_buildings=true`), preserving `v6`'s optional teacher soft distillation (`model.teacher_ckpt`, `model.distill_weight`, `model.distill_temp`).

```bash
uv run --no-sync train experiment=village_v6                                                # 659-class day flagship (bubbles + Night clutter, width=160)
uv run --no-sync train experiment=village_v6_lite                                           # 659-class day high-FPS lite tier on pseudo-v6
uv run --no-sync train experiment=village_v7                                                # 905-class dual-world flagship (day + builder base, width=160)
uv run --no-sync train experiment=village_v7_lite                                           # 905-class dual-world high-FPS lite tier
```

The input and decoding are the unit detector's, with 300 rows instead of 100 (a full base has well over 100 buildings) and 905 logits per row in `village_v7` / `village_v7_lite` (659 in `village_v6` / `village_v6_lite`, 631 in `village_v1`–`village_v5_lite`). The label map lists units (`0..143`), home-village buildings (`144..630`, `world: day`), overhead bubbles (`631..658`, expanded into `world: day` and `world: night` entries), and builder base buildings (`659..904`, `world: night`), so world-masking during decoding cleanly separates home village and builder base classes.

### From data to a validated model

The whole path runs from this repository and `data/coc/` alone. Every step reads only `data/coc/` and the checkpoint path it is given, and writes its run under `logs/<task>/runs/<date>_<time>/` (`paths.log_dir`).

1. **Supply `data/coc/`.** It is git-ignored, so each machine fills it: `raw/art/icons/<game version>/`, `raw/art/buildings/<game version>/` and a dated folder of `raw/screens/` per scout batch come from `ai_coc dataset icons`, `ai_coc dataset buildings` and `ai_coc dataset scout` (see [Where it comes from](#where-it-comes-from)); `eval/` and `raw/backgrounds/` are kept by hand and cannot be regenerated. Point `paths.coc_data_dir` at it if it lives elsewhere.

2. **Install** with the GPU and ONNX extras:

    ```bash
    uv sync --extra cu132 --extra onnx --all-groups
    ```

3. **Draw a synthetic set** into `synthetic/<YYYYMMDD>_<name>_<count>/`:

    ```bash
    uv run --no-sync synthesize name=20261201_village_20k count=20000
    ```

4. **Label real screens with a checkpoint** into `labels/<YYYYMMDD>_<source>_<labeler>/`, with `train.txt` and `val.txt` listing the screens of each part: a building detection at a final score of 0.7 or more becomes a label; any other detection at a final or centre score of 0.3 or more, and the card row `[0, 728, 1600, 900]`, become boxes nobody is charged for (or pass `army=true` when the folder carries `army.json` / `armies.json` to label non-edge card-row units instead); screens that are also test screens are refused. Pass the experiment that matches the labelling checkpoint (`experiment=village_v1`..`village_v5`):

    ```bash
    uv run --no-sync pseudo_label experiment=village_v5 ckpt_path=/path/to/checkpoint.ckpt name=20261202_scout_pseudo-v5 'frames=${paths.coc_data_dir}/raw/screens/20261201_scout_armies/*.png' army=true
    ```

5. **Name the data** in `configs/data/dataset/<name>.yaml` (the synthetic sets, train lists and val lists), such as `village_v5.yaml`, and **train** the matching `experiment=village_v*` on it (always starting fresh with `model.init_weights=null` for new generations). Validation labels reflect the labeller's own confident detections, so only the held-out exam set shows gains over the labeller:

    ```bash
    uv run --no-sync train experiment=village_v5
    ```

6. **Score the test set** (`eval/battle_cards/`, `eval/menus/`, `eval/villages/`), which no earlier step reads. The run writes `detect_report.json` (counts at `model.score_threshold`, 0.7, per class, per footprint and by building type) and `detect_review.png`; `model.score_threshold=0.3` counts at 0.3 instead:

    ```bash
    uv run --no-sync evaluate experiment=village_v5 trainer=gpu ckpt_path=/path/to/checkpoints/epoch_007.ckpt
    ```

7. **Export** to ONNX, with the label map written beside it as `<name>.labels.json`:

    ```bash
    uv run --no-sync export experiment=village_v5 ckpt_path=/path/to/checkpoints/epoch_007.ckpt output_path=/path/to/coc-village.onnx
    ```

## Field Segmentation

A standalone home-village dense segmentation pipeline (`FieldNet` + `FieldLitModule`) predicts 3 channels at stride 2 (`288 x 512` for `576 x 1024` input): `playable` (50x50 diamond), `no_deploy` (red-line and 1-tile dilated excluded tiles), and `wall` (exact `1x1` wall tile footprint). Ground-truth and pseudo-labelled masks are stored as RGB PNGs with per-channel values `{0, 128, 255}` (`0` negative, `128` ignore, `255` positive), paired with `labels.json` and optional `train.txt` / `val.txt` splits.

- **Prepare real lattice labels & frozen test set** from `raw/lattice/*.json` into `eval/field/` and `labels/20261207_field_lattice_v1/`:

    ```bash
    uv run --no-sync prepare_field_labels
    ```

- **Draw synthetic field data** (with randomized compartments, red-line ON/OFF zones, dark slate/underwater lawn diversity, and conditional HUD button masking):

    ```bash
    uv run --no-sync synthesize_field name=20261208_field_v3_15k count=15000
    ```

- **Pseudo-label real day screens** using 2x horizontal-flip TTA, geometric clamping (`no_deploy` outside `[2, 48]` / `y >= 727` and `wall` outside `[3, 47]` / `y >= 727` forced to `0`), active HUD button clamping (`clamp_hud_buttons=true`), and isometric red-line false-hole closing (`close_false_holes=true`):

    ```bash
    uv run --no-sync pseudo_label_field experiment=field_v2 ckpt_path=/path/to/checkpoint.ckpt name=20261208_field_pseudo_v3
    ```

- **Train, evaluate, predict, and export** (`field_v3` flagship `mobilenetv4_conv_medium` and `field_v3_lite` high-FPS `mobilenetv4_conv_small`):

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

The first channel covers the inner ground only. The outer deployment boundary remains unverified. Use the night checkpoint with its matching experiment. The two other channels learn from synthetic layouts and sprite matches on the training split. Real no-deploy references are one-tile expansions of annotated footprints and walls, so their scores measure agreement with this geometric rule.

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
