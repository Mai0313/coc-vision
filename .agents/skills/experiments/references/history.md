# Detector Generation & Ablation Ledger

## Generation Winners

All metrics below are measured on the fixed `107`-screen exam set (`1,078` home-village buildings across `86` `4x4`, `829` `3x3`, `163` `2x2`; `749` battle cards; `146` army-editor icons; `99` menu tiles; `21` donate icons; `12` hero portraits; `49` unseen hero skins) using single-frame `(1, 3, 576, 1024)` ONNX CPU latency (`CPUExecutionProvider`).

| Generation              | Experiment                   | Backbone & Head                                                                                                                                                                                                                         | CPU Latency (mean / med)                      | Buildings @0.7 (`right/wrong/missed`) | Class / Type `mAP50`                              | Key Milestone                                                                                                                                                                             |
| ----------------------- | ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- | ------------------------------------- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `v1`                    | `experiment=village_v1`      | `resnet18`, coupled FPN, `label_smoothing=0.1`                                                                                                                                                                                          | -                                             | `714 / 3 / 361`                       | `0.8907 / 0.9057`                                 | Pure synthetic baseline (`battle 743`, `2x2 44`)                                                                                                                                          |
| `v2` (`v2b`)            | `experiment=village_v2`      | `resnet18`, coupled FPN, fine-tuned from `v1` (`lr=0.0003`)                                                                                                                                                                             | -                                             | `937 / 7 / 134`                       | `0.9008 / 0.9317`                                 | Added `pseudo-v1` (`450` train / `50` val real screens, `real_share=0.3`)                                                                                                                 |
| `v3`                    | `experiment=village_v3`      | `resnet18`, coupled FPN, fine-tuned from `v2` (`lr=0.0002`)                                                                                                                                                                             | `42.0 / 41.2 ms`                              | `986 / 7 / 85`                        | `0.9149 / 0.9442`                                 | Added `pseudo-v2b` (`1,801` train / `200` val screens with card-row labels); bottled by `0.894` softmax cap from `label_smoothing=0.1` (`74` of `85` misses already boxed accurately)     |
| `v4` (`v4c`, champion)  | `experiment=village_v4`      | `mobilenetv4_conv_medium.e500_r256_in1k`, `CoC-RepNet` (`decoupled=true`, `detail_fusion=true`, `reparam_head=true`, `type_loss_weight=0.35`, `min_sigma_scale=0.75`, `label_smoothing=0.01`), fresh `init_weights=null` on `pseudo-v3` | `27.4 / 27.4 ms` (`1.53x` faster than `v3`)   | `1,033 / 8 / 37`                      | **`0.9415` / `0.9612`** (overall `0.9317` #1)     | Hit `v4` data ceiling (`95.8%`), recovered `2x2` (`146/163`), `tiles 96/99` (`99/99` @0.3), `editor 142/146`, `0` wrong on all standard unit types (`8` on unseen `skin`)                 |
| `v5` (`v5b`, champion)  | `experiment=village_v5`      | `mobilenetv4_conv_medium.e500_r256_in1k`, `CoC-RepNet` + Quality Focal (`quality_focal=true`) + CIoU (`ciou_loss=true`) + EMA (`ema_decay=0.999`), `real_share=0.45`, fresh `init_weights=null` on `pseudo-v4`                          | **`27.2 / 26.8 ms`** (`CPUExecutionProvider`) | **`1,041 / 10 / 27`**                 | **`0.9490` / `0.9609`** (overall **`0.9396`** #1) | `171,129` `pseudo-v4` labels (`-62%` ignored boxes vs `pseudo-v3`); new all-time overall `mAP50` (`0.9396`), `1,041 / 1,078` @0.7 (`1,050 / 1,078` @0.3), `false=42`, zero added CPU cost |
| `v5_lite` (`v5d`, lite) | `experiment=village_v5_lite` | `mobilenetv4_conv_small.e2400_r224_in1k`, `CoC-RepNet` + Quality Focal + CIoU + EMA (`ema_decay=0.999`), `real_share=0.45`, `12` epochs, fresh `init_weights=null` on `pseudo-v5`                                                       | **`16.5 / 16.1 ms`** (`60.5 FPS`)             | `1,039 / 10 / 29`                     | `0.9381` / **`0.9634`** (overall `0.9124`)        | Low-latency lite tier distilled from `v5` (`173,464` `pseudo-v5` labels); all-time #1 `building_types mAP50` (`0.9634`) and `2x2` (`154/163`) at `1.7x` lower latency than `v5`           |

## `v5` Exploratory Runs (`pseudo-v4` / `pseudo-v5`, fresh `init_weights=null`)

Letter suffixes (`a`–`d`) denote step order within each generation rather than cross-generation network architectures: `v5a` and `v5b` build directly on `v4c`'s full `CoC-RepNet` network rather than `v4b`. `v5` and `v5_lite` define accuracy vs latency product tiers rather than permanent architectures.

`v4c` relabelled the real screens into `pseudo-v4` (`171,129` labelled boxes and `6,673` ignored boxes vs `pseudo-v3`'s `162,519` / `17,757`). The promoted `v5b` checkpoint then relabelled them into `pseudo-v5` (`173,464` labelled / `3,709` ignored) for the featherweight `village_v5_lite` run (`v5d`).

### `v5a`: Data-Only `pseudo-v4` Control (`v4c` Architecture & Losses)

- **Why tested**: Isolate the effect of `pseudo-v4` labels alone before changing loss or regularization.
- **Result**: `27.1 / 26.9 ms` CPU; `@0.7`: `1,038 / 7 / 33` buildings (`4x4 82, 3x3 806, 2x2 150`), overall `mAP50 0.9210` (village `0.9354`, type `0.9482`), `false 62`, `battle 749/749`, `editor 139`, `tile 95`, `donate 19`, `skin wrong 0`; `@0.3`: `1,048` buildings (`type 1,055`).
- **Disposition**: Not promoted (kept as empirical baseline; adding Quality Focal + CIoU + EMA in `v5b` raised `@0.7` hits to `1,041`, cut `false` from `62` to `42`, and raised overall `mAP50` from `0.9210` to `0.9396`).
- **Reproduce**:

```bash
uv run --no-sync train experiment=village_v5 data.real_share=0.3 model.quality_focal=false model.ciou_loss=false model.ema_decay=0.0 tags=[village,v5a,data-only]
```

### `v5c`: Dilated Lateral P3 Fusion & Global 2D SE Prototype (Exploration Branch Only)

- **Why tested**: Evaluate dilated `RepDWConv` lateral P3 fusion and global 2D Squeeze-and-Excitation blocks on top of the `v5b` recipe during the `v5` exploration branch. Those experimental network blocks were removed from `src/` before merging `v5` because neither promoted config (`village_v5`, `village_v5_lite`) uses them; future generations can re-introduce or explore attention variants cleanly from scratch.
- **Result**: `28.7 / 28.4 ms` CPU (`+1.55 ms`); `@0.7`: `1,039 / 9 / 30` buildings (`4x4 81, 3x3 805, 2x2 153`), overall `mAP50 0.9256` (village `0.9345`, type `0.9609`), `false 44`, `battle 746`, `editor 145`, `tile 94`, `donate 19`, `skin wrong 5`; `@0.3`: `1,044` buildings (`editor 146/146`, `skin wrong 21`).
- **Disposition**: Not promoted under this dataset scale and hyperparameter setup (`editor` reached `145/146` and `2x2` reached `153`, while latency increased by `1.55 ms`, overall `mAP50` measured `0.9256` vs `0.9396`, and unseen `skin` false IDs `@0.3` measured `21` vs `13` on `v5b`).

### `v5d`: Promoted as `village_v5_lite` (`16.5 ms` High-FPS Tier)

- **Why tested**: Train `MobileNetV4-Small` (`1.7M` params) on `v5b`'s `pseudo-v5` labels (`173,464` labelled / `3,709` ignored) for `12` epochs with Quality Focal + CIoU + EMA.
- **Result**: **`16.5 / 16.1 ms`** CPU (**`60.5 FPS`**); `@0.7`: **`1,039 / 10 / 29`** buildings (`4x4 82, 3x3 803, 2x2` **`154`**), overall `mAP50 0.9124` (village `0.9381`, `building_types` **`0.9634`**), `false 60`, `battle 746`, `editor 141`, `tile 92`, `donate 17`, `skin wrong 2`; `@0.3`: `1,050` buildings (`type 1,059 = 98.2%`, `battle 749/749`, `2x2 156/163`).
- **Disposition**: Promoted as `experiment=village_v5_lite` (`data/dataset=village_v5_lite`).

## `v4` Controlled Ablations (`pseudo-v3`, `10` epochs, fresh `init_weights=null`)

All four runs started from clean ImageNet weights on `village_v4` (`+8,664` re-labelled real building boxes produced by `v3`). Non-winning configurations are omitted from `configs/` and reproduced directly via CLI overrides against `experiment=village_v4`:

### `v4a`: Decoupled Head + Sparse Top-300 + Calibrated Loss (Old `resnet18` Control)

- **Why tested**: Isolate head decoupling (`5x5 DWConv`), removing `label_smoothing=0.1` cap (`0.02`), and clean `Noisy Student` restart while holding `resnet18` constant.
- **Result**: `37.7 / 37.5 ms` CPU; `@0.7`: `1,033 / 9 / 36` buildings (`4x4 82, 3x3 804, 2x2 147`), overall `mAP50 0.9265` (class `0.9382`, type `0.9504`), `battle 746`, `editor 139`, `tile 94`, `donate 18`, `skin wrong 0`; `@0.3`: `1,048` buildings (`2x2 153`).
- **Outcome**: Not promoted (kept as `resnet18` proof; ~`40%` slower than `MobileNetV4`), though remains cleanest on unseen hero skins (`0/49`).
- **Reproduce**:

```bash
uv run --no-sync train experiment=village_v4 model.net.backbone=resnet18 model.net.detail_fusion=false model.net.reparam_head=false model.label_smoothing=0.02 model.type_loss_weight=0.0 model.min_sigma_scale=0.5 tags=[village,v4a,resnet18]
```

### `v4b`: Modern `MobileNetV4-Medium` + Plain Decoupled Head

- **Why tested**: Swap `resnet18` for ECCV 2024 `MobileNetV4-Conv-Medium` without `CoC-RepNet` additions.
- **Result**: `26.5 / 26.4 ms` CPU; `@0.7`: `1,033 / 8 / 37` buildings (`4x4 82, 3x3 808, 2x2 143`), overall `mAP50 0.9240` (class `0.9301`, type `0.9623`), `battle 748`, `editor 139`, `tile 90`, `donate 20`, `skin wrong 4`; `@0.3`: `1,048` buildings (`battle 749/749`, `donate 21/21`, `2x2 156`).
- **Outcome**: Runner-up (`0.9 ms` faster than `v4c` and top battle/type `mAP50`, but early downsampling cost `-4` on `2x2` buildings and `-6` on menu `tiles` vs `v4c`).
- **Reproduce**:

```bash
uv run --no-sync train experiment=village_v4 model.net.detail_fusion=false model.net.reparam_head=false model.label_smoothing=0.02 model.type_loss_weight=0.0 model.min_sigma_scale=0.5 tags=[village,v4b,mobilenetv4]
```

### `v4d`: Featherweight High-FPS (`MobileNetV4-Small` + `CoC-RepNet`)

- **Why tested**: Probe minimum channel capacity (`[32, 64, 96]`) for ultra-low-latency CPU deployment.
- **Result**: **`16.1 / 16.2 ms`** CPU (`62.1 FPS`, `2.61x` faster than `v3`); `@0.7`: `1,015 / 8 / 55` buildings (`4x4 82, 3x3 791, 2x2 142`), overall `mAP50 0.9165` (class `0.9351`, type `0.9582`), `battle 746`, `editor 133`, `tile 92`, `donate 20`, `skin wrong 1`; `@0.3`: `1,046` buildings (identical building count to `v4c`, proving lower `@0.7` hits come from slightly softer confidence on narrow channels).
- **Outcome**: Kept in ledger as high-FPS fallback (`+29` buildings and faster than `v3` by `2.61x`).
- **Reproduce**:

```bash
uv run --no-sync train experiment=village_v4 model.net.backbone=mobilenetv4_conv_small.e2400_r224_in1k model.label_smoothing=0.02 model.type_loss_weight=0.25 model.min_sigma_scale=0.65 tags=[village,v4d,featherweight]
```
