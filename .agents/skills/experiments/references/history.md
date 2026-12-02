# Detector Generation & Ablation Ledger

## Generation Winners

All metrics below are measured on the fixed `107`-screen exam set (`1,078` home-village buildings across `86` `4x4`, `829` `3x3`, `163` `2x2`; `749` battle cards; `146` army-editor icons; `99` menu tiles; `21` donate icons; `12` hero portraits; `49` unseen hero skins) using single-frame `(1, 3, 576, 1024)` ONNX CPU latency (`CPUExecutionProvider`).

| Generation             | Experiment              | Backbone & Head                                                                                                                                                                                                                         | CPU Latency (mean / med)                    | Buildings @0.7 (`right/wrong/missed`) | Class / Type `mAP50`                          | Key Milestone                                                                                                                                                                         |
| ---------------------- | ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ------------------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `v1`                   | `experiment=village_v1` | `resnet18`, coupled FPN, `label_smoothing=0.1`                                                                                                                                                                                          | -                                           | `714 / 3 / 361`                       | `0.8907 / 0.9057`                             | Pure synthetic baseline (`battle 743`, `2x2 44`)                                                                                                                                      |
| `v2` (`v2b`)           | `experiment=village_v2` | `resnet18`, coupled FPN, fine-tuned from `v1` (`lr=0.0003`)                                                                                                                                                                             | -                                           | `937 / 7 / 134`                       | `0.9008 / 0.9317`                             | Added `pseudo-v1` (`450` train / `50` val real screens, `real_share=0.3`)                                                                                                             |
| `v3`                   | `experiment=village_v3` | `resnet18`, coupled FPN, fine-tuned from `v2` (`lr=0.0002`)                                                                                                                                                                             | `42.0 / 41.2 ms`                            | `986 / 7 / 85`                        | `0.9149 / 0.9442`                             | Added `pseudo-v2b` (`1,801` train / `200` val screens with card-row labels); bottled by `0.894` softmax cap from `label_smoothing=0.1` (`74` of `85` misses already boxed accurately) |
| `v4` (`v4c`, champion) | `experiment=village_v4` | `mobilenetv4_conv_medium.e500_r256_in1k`, `CoC-RepNet` (`decoupled=true`, `detail_fusion=true`, `reparam_head=true`, `type_loss_weight=0.35`, `min_sigma_scale=0.75`, `label_smoothing=0.01`), fresh `init_weights=null` on `pseudo-v3` | `27.4 / 27.4 ms` (`1.53x` faster than `v3`) | `1,033 / 8 / 37`                      | **`0.9415` / `0.9612`** (overall `0.9317` #1) | Hit `v4` data ceiling (`95.8%`), recovered `2x2` (`146/163`), `tiles 96/99` (`99/99` @0.3), `editor 142/146`, `0` wrong on all standard unit types (`8` on unseen `skin`)             |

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
