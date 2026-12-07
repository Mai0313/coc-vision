---
name: experiments
description: >-
  Manage detector datasets, Hydra experiment configs, model architecture explorations, and the ablation ledger in coc-vision. Load before adding or changing anything under configs/, planning or running a new detector generation (pseudo-labelling, Noisy Student training, loss or backbone sweeps), or looking up past v1-v6 ablation recipes and benchmarks.
user-invocable: false
disable-slash-command: true
---

# CoC Vision Experiments

## Config Hygiene

- Keep `configs/model/` restricted to task bases (`mnist.yaml`, `unit_icons.yaml`, `village.yaml`, `field.yaml`). Do not add model variant files per experiment version.
- Put every architecture, backbone, loss, optimizer, schedule, and dataset override for a generation inside `configs/experiment/<task>_<version>.yaml`.
- Keep at most two product-tier configs per generation starting from `v5` (and for `field` starting from `v2`): `configs/experiment/<task>_v<N>.yaml` (flagship accuracy tier) and `configs/experiment/<task>_v<N>_lite.yaml` (low-latency high-FPS tier), paired with matching `configs/data/dataset/<task>_v<N>.yaml` and `<task>_v<N>_lite.yaml` (or shared dataset YAML when both tiers train on the same split).
- Treat `village_v<N>` and `village_v<N>_lite` strictly as product tiers rather than fixed architectures: future generations are free to adopt new backbones, necks, heads, or losses in code, while unused experimental blocks from non-promoted runs are removed from `src/` before merging.
- Record exploratory non-promoted runs (`v4a`, `v4b`, `v4d`, `v5a`, `v5c`) neutrally in [references/history.md](references/history.md) with their exact observed metrics rather than committing separate YAML files or judging an idea inherently poor from one run.
- Match dataset version names in `configs/data/dataset/<task>_<version>.yaml` (`village_v2.yaml` .. `village_v6.yaml`, `village_v5_lite.yaml`, `village_v6_lite.yaml`, `field_v1.yaml`, `field_v2.yaml`) to the experiment that introduced them. Once a folder under `synthetic/` or `labels/` is named by a dataset config, never mutate that folder in place; create a new dated folder and dataset file instead.
- All CLI entry points (`train`, `evaluate`, `predict`, `export`, `pseudo_label`, `pseudo_label_field`) accept `experiment=<name>` directly. `eval.yaml`, `predict.yaml`, `export.yaml`, `pseudo_label.yaml`, and `pseudo_label_field.yaml` apply `- _self_` after `- experiment: null`, keeping each task's `task_name` intact while `export` infers `(1, 3, H, W)` and output names (`["boxes", "scores", "class_logits"]` for `DetectNet`, `["field_logits"]` for `FieldNet`) from the datamodule and network.

## Iteration Cycle (`Noisy Student`)

1. Label newly collected `raw/screens/` with the previous champion using `pseudo_label` (`army=true` whenever the folder carries `army.json` or `armies.json` so non-edge battle cards are trained instead of ignored).
2. Point a new `configs/data/dataset/village_v<N>.yaml` at the new label splits and synthetic sets.
3. Start every new generation from clean ImageNet weights (`model.init_weights=null`) rather than fine-tuning the prior village checkpoint: weight chaining (`v1 -> v2b -> v3`) retains confirmation bias and stalled `v3` at `986 / 1,078`, whereas fresh Noisy Student training unlocked `1,033 / 1,078` on `v4` and `1,041 / 1,078` on `v5` (with Quality Focal + CIoU + EMA `0.999` + `real_share=0.45`).
4. Only commit or update `configs/experiment/village_v<N>.yaml` after scoring beats or matches the incumbent cleanly on speed and exam precision.

## Evaluating Candidates

- Never tune `score_threshold` (0.7) downward just to inflate hits; `0.7` is the real deployment gate.
- Run `evaluate experiment=... ckpt_path=...` at both `0.7` (real gate) and `0.3` (underlying recall ceiling to distinguish unseen data from soft confidence calibration).
- Export to ONNX (`export experiment=... ckpt_path=...`) and measure single-frame CPU latency (`CPUExecutionProvider`, batch 1, `576x1024`) alongside class/type `mAP50`, `2x2` building recall, menu `tile` / `editor` accuracy, and out-of-distribution `skin` false positives.
- Before chasing further architectural complexity on fixed data, verify whether remaining misses already lie at the training-data ceiling (`1,041 / 1,078` @0.7 and `1,050 / 1,078` @0.3 on `v5`, where unseen building levels/skins or ultra-rare objects dominate the ~`28` remaining misses).
