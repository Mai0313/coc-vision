# Detector Generation & Ablation Ledger

## Generation Winners

All metrics below are measured on the fixed `107`-screen exam set (`1,078` home-village buildings across `86` `4x4`, `829` `3x3`, `163` `2x2`; `749` battle cards; `146` army-editor icons; `99` menu tiles; `21` donate icons; `12` hero portraits; `49` unseen hero skins) using single-frame `(1, 3, 576, 1024)` ONNX CPU latency (`CPUExecutionProvider`).

| Generation              | Experiment                   | Backbone & Head                                                                                                                                                                                                                         | CPU Latency (mean / med)                      | Buildings @0.7 (`right/wrong/missed`) | Class / Type `mAP50`                              | Key Milestone                                                                                                                                                                               |
| ----------------------- | ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- | ------------------------------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `v1`                    | `experiment=village_v1`      | `resnet18`, coupled FPN, `label_smoothing=0.1`                                                                                                                                                                                          | -                                             | `714 / 3 / 361`                       | `0.8907 / 0.9057`                                 | Pure synthetic baseline (`battle 743`, `2x2 44`)                                                                                                                                            |
| `v2` (`v2b`)            | `experiment=village_v2`      | `resnet18`, coupled FPN, fine-tuned from `v1` (`lr=0.0003`)                                                                                                                                                                             | -                                             | `937 / 7 / 134`                       | `0.9008 / 0.9317`                                 | Added `pseudo-v1` (`450` train / `50` val real screens, `real_share=0.3`)                                                                                                                   |
| `v3`                    | `experiment=village_v3`      | `resnet18`, coupled FPN, fine-tuned from `v2` (`lr=0.0002`)                                                                                                                                                                             | `42.0 / 41.2 ms`                              | `986 / 7 / 85`                        | `0.9149 / 0.9442`                                 | Added `pseudo-v2b` (`1,801` train / `200` val screens with card-row labels); bottled by `0.894` softmax cap from `label_smoothing=0.1` (`74` of `85` misses already boxed accurately)       |
| `v4` (`v4c`, champion)  | `experiment=village_v4`      | `mobilenetv4_conv_medium.e500_r256_in1k`, `CoC-RepNet` (`decoupled=true`, `detail_fusion=true`, `reparam_head=true`, `type_loss_weight=0.35`, `min_sigma_scale=0.75`, `label_smoothing=0.01`), fresh `init_weights=null` on `pseudo-v3` | `27.4 / 27.4 ms` (`1.53x` faster than `v3`)   | `1,033 / 8 / 37`                      | **`0.9415` / `0.9612`** (overall `0.9317` #1)     | Hit `v4` data ceiling (`95.8%`), recovered `2x2` (`146/163`), `tiles 96/99` (`99/99` @0.3), `editor 142/146`, `0` wrong on all standard unit types (`8` on unseen `skin`)                   |
| `v5` (`v5b`, champion)  | `experiment=village_v5`      | `mobilenetv4_conv_medium.e500_r256_in1k`, `CoC-RepNet` + Quality Focal (`quality_focal=true`) + CIoU (`ciou_loss=true`) + EMA (`ema_decay=0.999`), `real_share=0.45`, fresh `init_weights=null` on `pseudo-v4`                          | **`27.2 / 26.8 ms`** (`CPUExecutionProvider`) | **`1,041 / 10 / 27`**                 | **`0.9490` / `0.9609`** (overall **`0.9396`** #1) | `171,129` `pseudo-v4` labels (`-62%` ignored boxes vs `pseudo-v3`); new all-time overall `mAP50` (`0.9396`), `1,041 / 1,078` @0.7 (`1,050 / 1,078` @0.3), `false=42`, zero added CPU cost   |
| `v5_lite` (`v5d`, lite) | `experiment=village_v5_lite` | `mobilenetv4_conv_small.e2400_r224_in1k`, `CoC-RepNet` + Quality Focal + CIoU + EMA (`ema_decay=0.999`), `real_share=0.45`, `12` epochs, fresh `init_weights=null` on `pseudo-v5`                                                       | **`16.5 / 16.1 ms`** (`60.5 FPS`)             | `1,039 / 10 / 29`                     | `0.9381` / **`0.9634`** (overall `0.9124`)        | Low-latency lite tier distilled from `v5` (`173,464` `pseudo-v5` labels); all-time #1 `building_types mAP50` (`0.9634`) and `2x2` (`154/163`) at `1.7x` lower latency than `v5`             |
| `v6` (`v6c`, flagship)  | `experiment=village_v6`      | `mobilenetv4_conv_medium.e500_r256_in1k`, `CoC-RepNet` (`width=160`), `16` epochs, `anneal_epochs=0`, `real_share=0.45`, `659` classes on `20261203_village_v6_20k` + `pseudo-v5`                                                       | **`31.1 / 30.7 ms`** (`CPUExecutionProvider`) | **`1,044 / 9 / 25`**                  | `0.9330` / `0.9489` (overall **`0.9350`**)        | All-time high `2,066` exam hits (`F=38`, `ed=145/146`, `tl=98/99`, `dn=21/21`), Night battle FP `11 -> 0`, `28`-class bubbles `0.9836 mAP50`, Guardian Shrine matte cleanup                 |
| `v6_lite` (`v6e`, lite) | `experiment=village_v6_lite` | `mobilenetv4_conv_small.e2400_r224_in1k`, `CoC-RepNet` (`width=128`), `12` epochs, `anneal_epochs=0`, `real_share=0.45`, `659` classes on `20261203_village_v6_20k` + `pseudo-v6` (`174,281` boxes)                                     | **`15.6 / 15.8 ms`** (`63.4 FPS`)             | `1,037 / 8 / 33`                      | **`0.9430`** / `0.9633` (overall **`0.9264`**)    | `+0.0140` overall `mAP50` over `v5_lite`, false boxes halved (`60 -> 31`), Night battle FP `23 -> 0`, and `eval300` bubbles `0.9913 mAP50` (`2,581/0/103`)                                  |
| `v7` (`v7b`, flagship)  | `experiment=village_v7`      | `mobilenetv4_conv_medium.e500_r256_in1k`, `CoC-RepNet` (`width=160`), `16` epochs, `anneal_epochs=0`, `real_share=0.45`, `905` classes (`+246` builder base) on `20261213_village_v7_day` + `v7_6k` + `night_pseudo_v7a` + `pseudo-v6`  | **`33.2 / 32.6 ms`** (`30.7 FPS`, `30.58 MB`) | **`1,045 / 9 / 24`**                  | `0.9345` / `0.9494` (overall `0.9321`)            | All-time high `2,068` day hits (`bat=749/749`, `tl=99/99`, `ed=144/146`, `bubbles 0.9895`) plus Builder Base Stage 1 `200/209` (`95.7%`), Stage 2 `163/167` (`97.6%`), Clock Tower `21/21`  |
| `v7_lite` (`v7b_lite`)  | `experiment=village_v7_lite` | `mobilenetv4_conv_small.e2400_r224_in1k`, `CoC-RepNet` (`width=128`), `12` epochs, `anneal_epochs=0`, `real_share=0.45`, `905` classes (`+246` builder base) on shared `village_v7` dataset                                             | **`14.2 / 14.0 ms`** (`71.4 FPS`, `7.06 MB`)  | `1,038 / 9 / 31`                      | **`0.9516`** / `0.9546` (overall **`0.9265`**)    | Beats `v6_lite` on day village `mAP50` (`0.9516`), total hits (`2,046`), and bubbles (`2,597/2,684`), plus Builder Base Stage 1 `196/209` (`93.8%`), Stage 2 `154/167` (`92.2%`, `0` wrong) |

## `v7` Dual-World Runs (`905` Classes: Home Village + Builder Base)

Appending `246` Builder Base building classes (`night_buildings=true`) after `v6`'s `659` classes (preserving indices `0..658` unchanged) enables a single detector for both villages. Builder base scoring uses `eval/night_benchmark` (`37` real screens: `16` Stage 1/2 battle openings with `209` + `167` boxes from the held-out `eval/night` split plus `21` own-village Clock Tower frames with `16` unselected and `5` selected). Idle single-frame CPU latencies were measured apples-to-apples (`CPUExecutionProvider`, batch 1, `576x1024`, `v6` = `32.36 ms`, `v6_lite` = `14.94 ms`).

### `v7a`: Initial Builder Base Teacher (`conv_medium`, `width=160`, `16` ep, `6k` synth + `night_village_sprites` + `pseudo-v5`)

- **Why tested**: Bootstrap real builder base pseudo-labels (`20261213_night_pseudo_v7a`, `527` train frames, `11,694` boxes) from sprite-matched real openings and `6,000` mixed day+night synthetic screens (`20261213_village_v7_6k`).
- **Result**: `30.58 MB` ONNX; night `@0.7`: Stage 1 types `199/209` (`95.2%`, exact `196/209`, `F=1`), Stage 2 types `151/167` (`90.4%`, exact `146/167`, `F=0`), Clock Tower `21/21`; bubbles `@0.7`: `0.9857` (`2,580/1/103`); day `107`-screen exam `@0.7`: `0.9162` (`2,037/18/111`, `village 1,039`, `ed 134`, `tl 90`) due to omitting `v6`'s `17,977` day synthetic screens.
- **Disposition**: Used as the `20261213_night_pseudo_v7a` night pseudo-labeller; replaced by `v7b` once `20261213_village_v7_day` (`17,977` day/card/menu synthetic screens) was restored.

### `v7b`: Promoted as `village_v7` (`conv_medium`, `width=160`, `16` ep, `23,977` synth + `night_pseudo_v7a` + `pseudo-v6`)

- **Why tested**: Combine `v6`'s day synthetic coverage (`20261213_village_v7_day`), `v7`'s labelled night synthetic screens (`20261213_village_v7_6k`), `v7a`'s night pseudo-labels (`20261213_night_pseudo_v7a`), and `pseudo-v6` day labels in one flagship run (`epoch_007.ckpt`, `val/right=0.9879`).
- **Result**: **`33.2 / 32.6 ms`** CPU (`30.7 FPS`, `30.58 MB`, ORT `1.91e-5`); day `@0.7`: **`2,068/18/80`** (all-time #1), `overall 0.9321`, `village 0.9345` (**`1,045/9/24`**, `type 1,052/2`, `2x2=154`), **`bat 749/749 (F=0)`**, **`tl 99/99`**, `ed 144/146`, `saved 22/22`, `dn 20/21` (`21/21` @0.3); night `@0.7`: `type mAP50 0.9998` (`0` wrong across all `397` boxes), Stage 1 types **`200/209 (95.7%)`** (exact `198/209`, `F=3`), Stage 2 types **`163/167 (97.6%, F=0)`** (exact `158/167`, **`167/167` @0.3**), Clock Tower **`21/21 (100% exact)`** (`16/16` unselected + `5/5` selected); `eval300` bubbles `@0.7`: **`0.9895`** (`2,593/1/90, F=5`).
- **Disposition**: Promoted as `experiment=village_v7` (`data/dataset=village_v7`).

### `v7b_lite`: Promoted as `village_v7_lite` (`conv_small`, `width=128`, `12` ep, shared `village_v7` dataset)

- **Why tested**: High-FPS dual-world lite tier trained on the exact same restored dataset (`epoch_010.ckpt`, `val/right=0.9751`).
- **Result**: **`14.2 / 14.0 ms`** CPU (`71.4 FPS`, `7.06 MB`, ORT `5.34e-5`); day `@0.7`: **`overall 0.9265`**, **`2,046/13/107`** (`F=39`), **`village 0.9516`** (`1,038/9/31`, `type 1,045/2`), `bat 746/749 (F=0)` (`749/749, F=0` @0.3), `ed 141/146`, `tl 93/99`, `skW=1`; night `@0.7`: `type mAP50 0.9999` (`0` wrong), Stage 1 types `196/209 (93.8%)` (exact `194/209`, `F=3`), Stage 2 types `154/167 (92.2%, F=0)` (exact `150/167`, **`167/167` @0.3**), Clock Tower `17/21` type (`21/21` type @0.3); `eval300` bubbles `@0.7`: `0.9842` (**`2,597/0/87, F=3`**).
- **Disposition**: Promoted as `experiment=village_v7_lite` (sharing `data/dataset=village_v7`).

## `v6` Exploratory Runs (`659` Classes + PR #29 GPU Batch Augmentation)

After PR `#29` (`Closes #28`) moved capture degradations/jitter to GPU batch ops (`18.5 GB -> 6.99 GB` host RAM, `690 s -> 400 s` Epoch 0 at `num_workers=2`), six `v6` runs evaluated `28` overhead bubble classes (`raw/art/bubbles/19.32.4`), Night-world synthetic clutter (`world="night"`, `label=-2`), additive black-matte sprite cleanup, annealing calibration, spatial hybrid attention, wider `width=160` heads, and soft distillation (`teacher_ckpt`). Bubble generalization was scored on held-out `synthetic/20261203_village_v6_eval300` (`2,684` GT bubbles, `scope="bubbles"`).

### `v6a`: `width=128` + `anneal_epochs=2` Control (`pseudo-v5`, `12` ep)

- **Why tested**: Baseline `v5` network size extended to `659` classes with final-2-epoch augmentation annealing.
- **Result**: `26.9 / 27.0 ms` CPU (`29.72 MB`); `@0.7`: overall `0.9266` (`2,059/17/90, F=45`), `village 0.9303` (`1,043/9/26, F=42`), `type 0.9463` (`1,050/2`), `bat 746/F=0`; `@0.3`: `2,072` (`bat 749/F=0`); `eval300` bubbles `@0.7`: **`0.9893`** (`2,575/0/109/F=4`).
- **Disposition**: Replaced (`anneal_epochs=2` sharpened scores on unannotated occluded edge buildings, raising `village` `false` to `42` vs `34` un-annealed).

### `v6b`: `MobileNetV4-Hybrid-Medium` Spatial Self-Attention (`pseudo-v5`, `12` ep, `anneal_epochs=0`)

- **Why tested**: Evaluate `mobilenetv4_hybrid_medium.ix_e550_r256_in1k` spatial self-attention with un-annealed training.
- **Result**: `50.0 / 49.9 ms` CPU (`35.58 MB`); `@0.7`: overall `0.9342` (`2,058/17/91, F=40`), **`village 0.9518`** (**`1,045/9/24`**, `F=36`, **`2x2=155`** all-time #1), **`type 0.9623`** (`1,052/2`), `bat 746/F=0`, `skW=4`; `@0.3`: `village 1,052/9/17`, `type 1,059/2 (98.24%)`; `eval300` bubbles `@0.7`: `0.9839` (`2,575/0/109/F=7`).
- **Disposition**: Used as the `pseudo-v6` relabeller (`174,281` labelled / `2,282` ignored across the 2,001 scout frames vs `pseudo-v5`'s `173,464 / 3,709`), not promoted to serving default due to `49.9 ms` CPU latency.
- **Reproduce**:

```bash
uv run --no-sync train experiment=village_v6 model.net.backbone=mobilenetv4_hybrid_medium.ix_e550_r256_in1k model.net.width=128 trainer.max_epochs=12 tags=[village,v6,v6b,hybrid]
```

### `v6c`: Promoted as `village_v6` (`conv_medium`, `width=160`, `16` ep, `pseudo-v5`)

- **Why tested**: Widen FPN/head towers (`width=160`) to absorb `659` classes without `hybrid_medium` latency cost.
- **Result**: **`31.1 / 30.7 ms`** CPU (`30.43 MB`, `epoch_010.ckpt`); `@0.7`: **`overall 0.9350`**, **`2,066/24/76`** (all-time #1), **`F=38`**, `village 0.9330` (`1,044/9/25, F=34`), `type 0.9489` (`1,051/2`), `bat 746/F=0`, `ed 145`, `tl 98`, `dn 21/21`; `@0.3`: `2,076` (`bat 749/F=1, tl 99/99`); `eval300` bubbles `@0.7`: `0.9836` (`2,574/0/110/F=5`).
- **Disposition**: Promoted as `experiment=village_v6`.

### `v6d`: `width=160` Trained on `pseudo-v6` (`12` ep, `anneal_epochs=0`)

- **Why tested**: Test whether `v6b`'s `pseudo-v6` labels transfer higher building accuracy into `width=160` `conv_medium`.
- **Result**: `30.3 / 30.3 ms` CPU (`30.43 MB`); `@0.7`: overall `0.9280` (`2,060/14/92, F=42`), `village 0.9329` (`1,044/9/25, F=39`), **`type 0.9630`**, `bat 747/F=0` (`0` FP @0.3 too); `eval300` bubbles `@0.7`: **`0.9898`** (`2,594/0/90`).
- **Disposition**: Kept as runner-up (`overall 0.9280` vs `v6c`'s `0.9350`).

### `v6e`: Promoted as `village_v6_lite` (`conv_small`, `width=128`, `12` ep, `pseudo-v6`)

- **Why tested**: Standalone lite tier trained on `pseudo-v6` (`teacher_ckpt=null`).
- **Result**: **`15.6 / 15.8 ms`** CPU (`6.94 MB`); `@0.7`: **`overall 0.9264`**, `2,044/13/109`, **`F=31`**, **`village 0.9430`** (`1,037/8/33`), `type 0.9633` (`1,043/2`), `bat 746/F=0`; `@0.3`: `2,067` (`bat 749/F=3`, `4x4=83`); `eval300` bubbles `@0.7`: **`0.9913`** (`2,581/0/103/F=4`, `@0.3: 2,635/1/48`).
- **Disposition**: Promoted as `experiment=village_v6_lite` (`data/dataset=village_v6_lite`).

### `v6f`: Teacher Soft-Distilled `village_v6_lite` (`distill_weight=0.5`, `distill_temp=2.0` from `v6c`)

- **Why tested**: Evaluate heatmap/classification soft distillation (`_distill_loss`) from `v6c` into `mobilenetv4_conv_small`.
- **Result**: **`14.9 / 14.9 ms`** CPU (`6.94 MB`); `@0.7`: overall `0.9212` (`2,043/19/104, F=36`), `village 0.9357` (`1,032/10/36`), `type 0.9528`, **`bat 749/749 (100%, F=0)`**; `eval300` bubbles `@0.7`: **`0.9918`** (`2,613/0/71/F=4`, `@0.3: 2,648/1/35`).
- **Disposition**: Not promoted as default (`v6e` scored higher on `@0.7` `overall` & `village` `mAP50` with fewer false boxes), while validating soft distillation on `battle` & `bubbles`.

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

## Field Segmentation (`v1`–`v2`)

Home-village 3-channel dense segmentation (`playable` 50x50 diamond, `no_deploy` red/excluded 1-tile dilated tiles, `wall` exact `1x1` wall tile footprint; RGB `{0, 128, 255}` masks) evaluated on `eval/field` (`30` unique real `both_red` frames), `labels/20261207_field_lattice_v1/val.txt` (`102` real frames), and `synthetic/20261207_field_v1_eval300` (`300` frames: `161` `red_line=ON`, `139` `red_line=OFF`), using single-frame `(1, 3, 576, 1024)` ONNX `CPUExecutionProvider` latency.

| Run                 | Experiment / Tier                              | Backbone & Stride                             | ONNX Size / CPU Med Latency                          | `eval/field` (`30` `both_red`: fit / `playable` IoU / corner err med,p90,max / outer FP `no_deploy`,`wall`) | `lattice_v1` Val (`102`: corner err med,max / outer FP) | `eval300` Synth (`mean_iou`, ON/OFF `no_deploy`/`wall` IoU) |
| ------------------- | ---------------------------------------------- | --------------------------------------------- | ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | ----------------------------------------------------------- |
| `field_v1a`         | Stage 1 Lite (`25` ep)                         | `mobilenetv4_conv_small`, `s=4`, `fpn=64/32`  | `5.444 MB` / `9.30 ms` (`105.6 FPS`, ORT `1.28e-4`)  | `100%` / `0.99385` / `2.71, 4.22, 17.72 px` / `2.67%, 7.42%`                                                | `2.34, 4.94 px` / `1.44%, 10.76%`                       | `0.9746`, ON `0.9905/0.9397`, OFF `0.9827/0.9386`           |
| `field_v1b`         | Stage 1 Teacher (`25` ep)                      | `mobilenetv4_conv_medium`, `s=2`, `fpn=64/32` | `28.205 MB` / `30.48 ms` (`32.6 FPS`, ORT `6.93e-5`) | `100%` / `0.99624` / `0.81, 1.42, 18.91 px` / `2.31%, 8.28%`                                                | `0.44, 3.75 px` / `1.72%, 12.15%`                       | `0.9831`, ON `0.9939/0.9604`, OFF `0.9894/0.9569`           |
| **`field_v2`**      | **`experiment=field_v2`** (Flagship, `25` ep)  | `mobilenetv4_conv_medium`, `s=2`, `fpn=64/32` | `28.205 MB` / `31.33 ms` (`30.9 FPS`, ORT `4.73e-5`) | **`100%` / `0.99728` / `0.71, 1.27, 2.95 px` / `0.0054%, 0.0046%`**                                         | **`0.44, 3.32 px` / `0.0082%, 0.0088%`**                | `0.9831`, ON `0.9938/0.9610`, OFF `0.9891/0.9562`           |
| **`field_v2_lite`** | **`experiment=field_v2_lite`** (Lite, `25` ep) | `mobilenetv4_conv_small`, `s=2`, `fpn=48/24`  | `5.350 MB` / `13.21 ms` (`73.6 FPS`, ORT `1.29e-4`)  | **`100%` / `0.99552` / `0.85, 1.74, 4.45 px` / `0.0063%, 0.0078%`**                                         | **`0.57, 3.43 px` / `0.0124%, 0.0133%`**                | `0.9719`, ON `0.9894/0.9344`, OFF `0.9791/0.9313`           |

- **Key Stage 2 finding (`pseudo_label_field`)**: Clamping `no_deploy` outside `[2, 48]` or `y >= 727` and `wall` outside `[3, 47]` or `y >= 727` to confident `MASK_NEG (0)` across `2,196` accepted real day frames (`2,038` train / `158` val) eliminated outer-scenery and HUD false-positive speckles (`no_deploy_fp_outside_pct`: `2.31% -> 0.0054%`; `wall_fp_outside_pct`: `8.28% -> 0.0046%`) and cut worst-case `eval/field` corner error from `18.91 px` to `2.95 px`.

## Field Segmentation (`v3`)

Three-stage upgrade (`20261208_field_v3_15k` with per-button conditional HUD masking & dark slate lawn diversity + `±0.75` isometric red-line false-hole closing with `max_false_hole_area=2500` + `clamp_hud_buttons=true` / `close_false_holes=true` + `channel_weights=[1.0, 2.5, 1.0]`) evaluated apples-to-apples on `synthetic/20261208_field_v3_eval300` (`300`), `eval/field` (`33`), `labels/20261207_field_lattice_v1/val.txt` (`102`), and `labels/20261208_field_pseudo_v3/val.txt` (`161`).

| Run                 | Experiment / Tier                              | Backbone & Stride                               | ONNX Size / Idle CPU Latency                          | `eval/field` (`33`: `playable` / `corner_err` med,p90,max / False Holes / Real Holes / HUD `no_deploy`,`wall` Bleed) | `lattice_v1` Val (`102`: `corner_err` med,p90 / False Holes / Real Holes / HUD Bleed) | `v3_eval300` (`mean_iou`, `playable`/`no_deploy`/`wall`) |
| ------------------- | ---------------------------------------------- | ----------------------------------------------- | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| `field_v2`          | Baseline Flagship (`25` ep)                    | `mobilenetv4_conv_medium`, `s=2`, `fpn=64/32`   | `28.205 MB` / `30.93 ms` (`32.34 FPS`, ORT `3.05e-5`) | `0.99728` / `0.74, 1.19, 2.87 px` / `162 (3,802 px)` / `34 (3,157 px)` / `13.21%, 6.55%`                             | `0.46, 1.04 px` / `1,042 (31,403 px)` / `97 (39,696 px)` / `11.69%, 5.20%`            | `0.97050` (`0.99886` / `0.98989` / `0.92275`)            |
| `field_v2_lite`     | Baseline Lite (`25` ep)                        | `mobilenetv4_conv_small`, `s=2`, `fpn=48/24`    | `5.350 MB` / `12.77 ms` (`78.32 FPS`, ORT `1.35e-4`)  | `0.99552` / `0.95, 1.63, 4.35 px` / `159 (3,190 px)` / `30 (2,876 px)` / `13.76%, 6.54%`                             | `0.56, 1.21 px` / `1,157 (25,415 px)` / `95 (35,987 px)` / `11.55%, 5.02%`            | `0.96249` (`0.99821` / `0.98258` / `0.90668`)            |
| `field_v3_teacher`  | Stage 3B Teacher (`25` ep)                     | `mobilenetv4_hybrid_medium`, `s=2`, `fpn=96/48` | — (`8.7M` params offline)                             | `0.99744` / `0.58, 1.29, 2.13 px` / `47 (328 px)` / `30 (2,799 px)` / `0.072%, 0.014%`                               | `0.42, 1.03 px` / `249 (2,462 px)` / `97 (38,890 px)` / `0.010%, 0.002%`              | `0.98292` (`0.99879` / `0.99093` / `0.95904`)            |
| **`field_v3`**      | **`experiment=field_v3`** (Flagship, `25` ep)  | `mobilenetv4_conv_medium`, `s=2`, `fpn=64/32`   | `28.203 MB` / `30.79 ms` (`32.48 FPS`, ORT `2.50e-5`) | **`0.99731` / `0.45, 1.63, 3.33 px` / `30 (287 px, -92.5%)` / `31 (2,701 px)` / `0.051%, 0.007%` (`-99.6%`)**        | **`0.43, 1.00 px` / `149 (1,415 px, -95.5%)` / `91 (38,672 px)` / `0.003%, 0.001%`**  | **`0.98413` (`0.99882` / `0.99201` / `0.96156`)**        |
| **`field_v3_lite`** | **`experiment=field_v3_lite`** (Lite, `25` ep) | `mobilenetv4_conv_small`, `s=2`, `fpn=48/24`    | `5.348 MB` / `12.75 ms` (`78.43 FPS`, ORT `8.08e-5`)  | **`0.99597` / `0.99, 1.95, 3.33 px` / `57 (264 px, -91.7%)` / `30 (2,755 px)` / `0.082%, 0.017%`**                   | **`0.67, 1.38 px` / `295 (2,501 px, -90.2%)` / `94 (36,011 px)` / `0.015%, 0.004%`**  | **`0.97441` (`0.99816` / `0.98627` / `0.93880`)**        |

- **Key `v3` findings**:
    - **Teacher stability fix**: `mobilenetv4_hybrid_medium` MQA self-attention spiked under `lr=1e-3` + `bf16-mixed` without clipping at epoch 6 (`val/mean_iou` `0.9717 -> 0.2176`); lowering to `model.lr=3e-4`, `model.warmup_epochs=3`, and `trainer.gradient_clip_val=1.0` (added to `field_v3.yaml` / `field_v3_lite.yaml`) trained cleanly to `0.98292` on `v3_eval300`.
    - **False-hole closing & HUD button masking**: Filtering red strokes along CoC isometric slopes `±0.75`, closing interior holes lacking red-line perimeter support (`max_false_hole_area=2500` in `field_geometry.py`, `close_false_holes=true` in `pseudo_label_field.py`), and detecting/clamping active bottom HUD buttons (`clamp_hud_buttons=true`) cut false-hole pixels by `92.5%` on `eval/field` (`3,802 -> 287 px`) and `95.5%` on `lattice_v1/val` (`31,403 -> 1,415 px`), and cut HUD `no_deploy` bleed by `99.6%` (`13.21% -> 0.0509%`), while preserving real enclosed deployable pockets (`31` / `2,701 px` on `eval/field`).
    - **Loss reweighting**: Setting `channel_weights=[1.0, 2.5, 1.0]` raised `no_deploy` focus without hurting `playable` (`0.99882`) or `wall` (`0.96156`, `+0.0388` over `v2` on `v3_eval300`).

## Builder Base Field Segmentation (`field_night_v1`)

Standalone night segmentation (`experiment=field_night_v1`, `mobilenetv4_conv_small`, `s=2`, `fpn=48/24`, `3` channels: `inner_ground` `34x34`, `no_deploy`, `wall`) trained on `synthetic/20261212_night_field_v1_2400` + `labels/20261212_night_field_sprites` (`562` real openings) and evaluated across all `16` real held-out Stage 1 and Stage 2 openings (`eval/night_field` + `eval/night_field_followup`):

- **ONNX & Speed**: `5.35 MB`, idle CPU **`13.5 ms` med (`74.2 FPS`, p95 `14.7 ms`, ORT `4.81e-5`)**.
- **Real 16-frame aggregate IoU**: `inner_ground` **`0.9843`**, `no_deploy` **`0.9781`**, `wall` **`0.8308`** (`eval/night_field_followup` 8-frame subset: `0.9755` / `0.9819` / `0.8460`).
- **Scope boundary**: Channel 0 covers the `34x34` inner ground only; the outer deployment boundary remains unverified live, and real `no_deploy` references are one-tile expansions of annotated footprints and walls.
