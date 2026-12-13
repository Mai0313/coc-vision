"""Generate pseudo-labelled field segmentation masks on clean real day screens using flip TTA."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
import hashlib
from pathlib import Path, PurePosixPath

from PIL import Image
import hydra
import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812

from coc_vision.utils import RankedLogger, setup_project_root
from coc_vision.data.components.eval_guard import refuse_eval
from coc_vision.models.components.field_geometry import (
    MASK_NEG,
    MASK_POS,
    SCREEN_H,
    SCREEN_W,
    MASK_IGNORE,
    FIELD_CHANNELS,
    FieldLattice,
    encode_field_mask,
    detect_hud_buttons,
    fit_lattice_from_mask,
    render_hud_button_mask,
    classify_no_deploy_holes,
)
from coc_vision.data.components.unit_icon_datasets import to_tensor

if TYPE_CHECKING:
    from collections.abc import Iterable

    from omegaconf import DictConfig

    from coc_vision.models.field_module import FieldLitModule

_PROJECT_ROOT = setup_project_root(__file__)
_CONFIG_DIR = str(_PROJECT_ROOT / "configs")

log = RankedLogger(__name__, rank_zero_only=True)
# Real red-line-ON frames carry thousands of isometric red pixels along the no_deploy boundary vs <= 35 on OFF frames.
_MIN_BOUNDARY_RED_PX = 100


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _eval_signatures(eval_dir: Path | None) -> tuple[set[str], set[int], set[str]]:
    """Collect filenames, file sizes, and SHA-256 digests under `eval_dir`."""
    if eval_dir is None or not eval_dir.exists():
        return set(), set(), set()
    files = [p for p in eval_dir.rglob("*") if p.is_file()]
    names = {p.name for p in files}
    sizes = {p.stat().st_size for p in files}
    digests = {_sha256(p) for p in files}
    return names, sizes, digests


def _is_eval_match(path: Path, names: set[str], sizes: set[int], digests: set[str]) -> bool:
    if path.name in names:
        return True
    sz = path.stat().st_size
    return sz in sizes and _sha256(path) in digests


def _load_worlds_tsv(folder: Path) -> dict[str, str]:
    tsv = folder / "worlds.tsv"
    if not tsv.is_file():
        return {}
    mapping: dict[str, str] = {}
    for line in tsv.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            stem = PurePosixPath(parts[0].replace("\\", "/")).stem
            mapping[stem] = parts[1].lower()
    return mapping


def _index_lattice_frames(frames: list[Any], index: dict[str, dict[str, Any]]) -> None:
    for fr in frames:
        if not isinstance(fr, dict) or not fr.get("path"):
            continue
        norm_path = str(fr["path"]).replace("\\", "/")
        if "/eval/" in norm_path or norm_path.startswith("eval/"):
            continue
        fp = PurePosixPath(norm_path)
        if fp.parent.name:
            index[f"{fp.parent.name}/{fp.stem}"] = fr


def _index_lattice_json(
    data: dict[str, Any], fallback_stem: str, index: dict[str, dict[str, Any]]
) -> None:
    if isinstance(data.get("frames"), list):
        _index_lattice_frames(data["frames"], index)
        return
    if isinstance(data.get("records"), list):
        for rec in data["records"]:
            if isinstance(rec, dict) and rec.get("id"):
                index[str(rec["id"])] = rec
        return
    if "anchor" in data:
        index[str(data.get("id") or fallback_stem)] = data
        return
    for k, v in data.items():
        if isinstance(v, dict):
            index[str(k)] = v


def _load_lattice_index(lattice_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Load `raw/lattice/*.json` metadata indexed strictly by `<folder>/<stem>`."""
    if lattice_dir is None or not lattice_dir.is_dir():
        return {}
    index: dict[str, dict[str, Any]] = {}
    for jf in sorted(lattice_dir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            _index_lattice_json(data, jf.stem, index)
    return index


def _extract_lattice(entry: dict[str, Any] | None) -> tuple[FieldLattice | None, str]:
    if not isinstance(entry, dict):
        return None, "unknown"
    if "outcome" in entry or "fit" in entry:
        outcome = str(entry.get("outcome", ""))
        if outcome != "fitted":
            return None, outcome or "failed"
        found = (entry.get("fit") or {}).get("found")
        if not isinstance(found, dict):
            return None, "failed"
        ai = str(found.get("anchor_i", ""))
        aj = str(found.get("anchor_j", ""))
        anchor = "both_red" if ai == "red_line" and aj == "red_line" else f"{ai}+{aj}"
        lat = FieldLattice(float(found["period"]), float(found["u0"]), float(found["v0"]))
        return lat, anchor
    anchor = str(entry.get("anchor", "unknown"))
    lat_raw = entry.get("lattice", entry)
    if isinstance(lat_raw, dict) and "period" in lat_raw and "u0" in lat_raw and "v0" in lat_raw:
        lat = FieldLattice(float(lat_raw["period"]), float(lat_raw["u0"]), float(lat_raw["v0"]))
        return lat, anchor
    return None, anchor


def _threshold_tta(
    p1: np.ndarray, p2: np.ndarray, pos_thr: float, neg_thr: float, agree_tol: float
) -> np.ndarray:
    p_avg = 0.5 * (p1 + p2)
    diff = np.abs(p1 - p2)
    agree = diff <= agree_tol
    out = np.full(p_avg.shape, MASK_IGNORE, dtype=np.uint8)
    out[(p_avg >= pos_thr) & agree] = MASK_POS
    out[(p_avg <= neg_thr) & agree] = MASK_NEG
    return out


def _binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    return inter / union if union > 0.0 else 1.0


def _collect_screen_paths(
    screens_dir: Path,
    exclude_dirs: set[str],
    eval_sigs: tuple[set[str], set[int], set[str]],
    lattice_index: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[Path], int, int]:
    names, sizes, digests = eval_sigs
    kept: list[Path] = []
    skipped_eval = 0
    skipped_non_day = 0
    worlds_cache: dict[Path, dict[str, str]] = {}

    for path in sorted(screens_dir.rglob("*.png")):
        if any(part in exclude_dirs for part in path.parts):
            continue
        if _is_eval_match(path, names, sizes, digests):
            skipped_eval += 1
            continue
        folder = path.parent
        if folder not in worlds_cache:
            worlds_cache[folder] = _load_worlds_tsv(folder)
        world = worlds_cache[folder].get(path.stem) or worlds_cache[folder].get(path.name, "day")
        if world != "day":
            skipped_non_day += 1
            continue
        if lattice_index is not None:
            rec_id = f"{folder.name}/{path.stem}"
            lat_entry = lattice_index.get(rec_id)
            if isinstance(lat_entry, dict) and (
                str(lat_entry.get("world", "")).lower() == "night"
                or str(lat_entry.get("outcome", "")).lower() == "night"
            ):
                skipped_non_day += 1
                continue
        kept.append(path)
    return kept, skipped_eval, skipped_non_day


def _load_val_stems(paths: Iterable[str]) -> set[str]:
    stems: set[str] = set()
    for p_str in paths:
        p = Path(p_str)
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                val = line.strip()
                if val:
                    stems.add(Path(val).stem)
    return stems


def _apply_geometric_clamp(
    no_deploy_u8: np.ndarray,
    wall_u8: np.ndarray,
    lattice: FieldLattice,
    extra_hud_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Clamp `no_deploy` outside `[2, 48]` / HUD and `wall` outside `[3, 47]` / HUD to `MASK_NEG`."""
    mh, mw = no_deploy_u8.shape
    out_hw = (mh, mw)
    buildable_mask = lattice.render_diamond_mask(
        out_hw, screen_hw=(SCREEN_H, SCREEN_W), lo=3.0, hi=47.0
    )
    no_deploy_bounds = lattice.render_diamond_mask(
        out_hw, screen_hw=(SCREEN_H, SCREEN_W), lo=2.0, hi=48.0
    )
    ys = (np.arange(mh, dtype=np.float32) + 0.5) * (SCREEN_H / mh)
    hud_mask = (ys >= 727.0)[:, None]
    if extra_hud_mask is not None:
        hud_mask = hud_mask | extra_hud_mask

    clamped_nd = no_deploy_u8.copy()
    clamped_nd[(~no_deploy_bounds) | hud_mask] = MASK_NEG

    clamped_wall = wall_u8.copy()
    clamped_wall[(~buildable_mask) | hud_mask] = MASK_NEG
    return clamped_nd, clamped_wall


def _refine_no_deploy_holes(
    screen_rgb: np.ndarray,
    no_deploy_u8: np.ndarray,
    avg_nd: np.ndarray,
    lattice: FieldLattice,
    hud_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Close false interior `no_deploy` holes and mark ambiguous holes as `MASK_IGNORE`."""
    mh, mw = no_deploy_u8.shape
    nd_bounds = lattice.render_diamond_mask(
        (mh, mw), screen_hw=(SCREEN_H, SCREEN_W), lo=2.0, hi=48.0
    )
    valid_fill = nd_bounds & (~hud_mask)
    # Threshold raw averaged probability so uncertain 128 pixels inside tiny holes still count as enclosed.
    nd_bin = (avg_nd >= 0.5) & valid_fill
    false_hole_mask, ambiguous_hole_mask, hole_stats = classify_no_deploy_holes(
        screen_rgb, nd_bin, nd_bounds, hud_mask, min_boundary_red_px=_MIN_BOUNDARY_RED_PX
    )
    out = no_deploy_u8.copy()
    out[false_hole_mask & valid_fill] = MASK_POS
    out[ambiguous_hole_mask & valid_fill] = MASK_IGNORE
    return out, hole_stats


def _postprocess_masks(
    screen_rgb: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    active_lat: FieldLattice,
    cfg: DictConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Threshold, geometrically clamp, and optionally refine `no_deploy` and `wall` masks."""
    pos_thr = float(cfg.pos_thr)
    neg_thr = float(cfg.neg_thr)
    agree_tol = float(cfg.agree_tol)
    clamp_hud_buttons = bool(cfg.get("clamp_hud_buttons", True))
    close_false_holes = bool(cfg.get("close_false_holes", True))

    no_deploy_u8 = _threshold_tta(p1[1], p2[1], pos_thr, neg_thr, agree_tol)
    wall_u8 = _threshold_tta(p1[2], p2[2], pos_thr, neg_thr, agree_tol)

    mh, mw = no_deploy_u8.shape
    ys = (np.arange(mh, dtype=np.float32) + 0.5) * (SCREEN_H / mh)
    hud_bottom = (ys >= 727.0)[:, None]
    btn_mask: np.ndarray | None = None
    hud_buttons_clamped = 0
    if clamp_hud_buttons:
        active_btns = detect_hud_buttons(screen_rgb)
        btn_mask = render_hud_button_mask(active_btns, (mh, mw))
        hud_buttons_clamped = sum(1 for v in active_btns.values() if v)
    hud_mask = (hud_bottom | btn_mask) if btn_mask is not None else hud_bottom

    no_deploy_u8, wall_u8 = _apply_geometric_clamp(
        no_deploy_u8, wall_u8, active_lat, extra_hud_mask=btn_mask
    )
    hole_stats: dict[str, int] = {}
    if close_false_holes:
        avg_nd = 0.5 * (p1[1] + p2[1])
        no_deploy_u8, hole_stats = _refine_no_deploy_holes(
            screen_rgb, no_deploy_u8, avg_nd, active_lat, hud_mask
        )

    frame_stats = {
        "real_holes_kept": int(hole_stats.get("real_holes", 0)),
        "false_holes_closed": int(hole_stats.get("false_holes", 0)),
        "ambiguous_holes_ignored": int(hole_stats.get("ambiguous_holes", 0)),
        "false_hole_px_closed": int(hole_stats.get("false_hole_px", 0)),
        "hud_buttons_clamped": hud_buttons_clamped,
    }
    return no_deploy_u8, wall_u8, frame_stats


def _label_one_frame(
    model: FieldLitModule,
    path: Path,
    device: torch.device,
    cfg: DictConfig,
    lattice_index: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any], np.ndarray, dict[str, int]] | None:
    """Run 2x flip-TTA on one frame and return `(kind, record_meta, mask_rgb, frame_stats)` or `None`."""
    image_size = (int(cfg.image_size[0]), int(cfg.image_size[1]))
    mask_cfg = cfg.get("mask_size", (288, 512))
    mask_size = (int(mask_cfg[0]), int(mask_cfg[1]))
    max_period_diff = float(cfg.max_period_diff)
    min_tta_iou = float(cfg.min_tta_iou)
    coc_root = Path(str(cfg.paths.coc_data_dir)).resolve()
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(coc_root):
        msg = f"Screen {resolved_path} lies outside coc_data_dir {coc_root}."
        raise ValueError(msg)

    with Image.open(resolved_path) as im:
        rgb = im.convert("RGB")
        screen_rgb = np.asarray(rgb, dtype=np.uint8)
        img_t = to_tensor(rgb, image_size).unsqueeze(0).to(device)
    p1_t = torch.sigmoid(model.forward(img_t))
    p2_t = torch.sigmoid(model.forward(img_t.flip(-1))).flip(-1)
    if p1_t.shape[-2:] != mask_size:
        p1_t = F.interpolate(p1_t, size=mask_size, mode="bilinear", align_corners=False)
        p2_t = F.interpolate(p2_t, size=mask_size, mode="bilinear", align_corners=False)
    p1 = p1_t[0].cpu().numpy()
    p2 = p2_t[0].cpu().numpy()
    p_avg = 0.5 * (p1 + p2)

    rel_img = resolved_path.relative_to(coc_root).as_posix()
    rec_id = f"{path.parent.name}/{path.stem}"
    lat_entry = lattice_index.get(rec_id)
    gt_lat, anchor = _extract_lattice(lat_entry)

    mh, mw = mask_size
    if anchor == "both_red" and gt_lat is not None:
        active_lat = gt_lat
        playable_u8 = np.where(
            active_lat.render_diamond_mask((mh, mw), screen_hw=(SCREEN_H, SCREEN_W)),
            MASK_POS,
            MASK_NEG,
        ).astype(np.uint8)
        kind = "both_red"
    else:
        fitted, diag = fit_lattice_from_mask(
            p_avg[0], screen_hw=(SCREEN_H, SCREEN_W), threshold=0.5
        )
        tta_iou = _binary_iou(p1[0] >= 0.5, p2[0] >= 0.5)
        if (
            fitted is None
            or float(diag.get("period_diff_px", 999.0)) > max_period_diff
            or tta_iou < min_tta_iou
        ):
            return None
        active_lat = fitted
        playable_u8 = _threshold_tta(
            p1[0], p2[0], float(cfg.pos_thr), float(cfg.neg_thr), float(cfg.agree_tol)
        )
        kind = "fitted"

    lat_out = {"period": active_lat.period, "u0": active_lat.u0, "v0": active_lat.v0}
    no_deploy_u8, wall_u8, frame_stats = _postprocess_masks(screen_rgb, p1, p2, active_lat, cfg)
    mask_rgb = encode_field_mask(playable_u8, no_deploy_u8, wall_u8)
    record = {
        "id": rec_id,
        "image": rel_img,
        "mask": f"{path.parent.name}_{path.stem}.png",
        "lattice": lat_out,
        "has_red_line": bool((no_deploy_u8 == MASK_POS).any()),
        "anchor": anchor,
        "source": "pseudo_real",
    }
    return kind, record, mask_rgb, frame_stats


@torch.inference_mode()
def run_pseudo_label_field(cfg: DictConfig) -> dict[str, Any]:
    """Run 2x flip-TTA pseudo-labelling and write `labels.json`, `masks/`, and split lists.

    Args:
        cfg: Hydra configuration for `pseudo_label_field`.

    Returns:
        Summary statistics dictionary also written to `pseudo_stats.json`.
    """
    if cfg.model.get("world", "day") != "day":
        raise ValueError("pseudo_label_field only supports the home village.")
    screens_dir = Path(str(cfg.screens_dir))
    lattice_dir = Path(str(cfg.lattice_dir)) if cfg.get("lattice_dir") else None
    eval_dir = Path(str(cfg.eval_dir)) if cfg.get("eval_dir") else None
    out_dir = Path(str(cfg.out_dir))
    refuse_eval(eval_dir, [out_dir, screens_dir])
    if out_dir.exists() and any(out_dir.iterdir()) and not bool(cfg.get("overwrite", False)):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory {out_dir} without overwrite=true."
        )
    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: FieldLitModule = hydra.utils.instantiate(cfg.model)
    ckpt = torch.load(Path(str(cfg.ckpt_path)), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.on_load_checkpoint(ckpt)
    model.eval().to(device)

    exclude_dirs = {str(d) for d in cfg.get("exclude_dirs", ("20261129_scout_tests",))}
    val_folders = {
        str(d)
        for d in cfg.get("val_folders", ("20261206_attack_farming", "20261207_attack_farming"))
    }
    val_stems = _load_val_stems(cfg.get("val_stem_files", ()))

    eval_sigs = _eval_signatures(eval_dir)
    lattice_index = _load_lattice_index(lattice_dir)
    screen_paths, skipped_eval, skipped_non_day = _collect_screen_paths(
        screens_dir, exclude_dirs, eval_sigs, lattice_index=lattice_index
    )

    records: list[dict[str, Any]] = []
    train_ids: list[str] = []
    val_ids: list[str] = []
    counts = {"both_red": 0, "fitted": 0, "rejected": 0}
    agg_stats = {
        "real_holes_kept": 0,
        "false_holes_closed": 0,
        "ambiguous_holes_ignored": 0,
        "false_hole_px_closed": 0,
        "hud_buttons_clamped": 0,
    }

    for path in screen_paths:
        res = _label_one_frame(model, path, device, cfg, lattice_index)
        if res is None:
            counts["rejected"] += 1
            continue
        kind, record, mask_rgb, frame_stats = res
        counts[kind] += 1
        for k, v in frame_stats.items():
            agg_stats[k] += v
        Image.fromarray(mask_rgb, mode="RGB").save(masks_dir / str(record["mask"]))
        records.append(record)
        rec_id = str(record["id"])
        if path.parent.name in val_folders or path.stem in val_stems:
            val_ids.append(rec_id)
        else:
            train_ids.append(rec_id)

    payload = {
        "version": 1,
        "channels": list(FIELD_CHANNELS),
        "image_root": ".",
        "mask_root": "masks",
        "records": records,
    }
    (out_dir / "labels.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out_dir / "train.txt").write_text(
        "\n".join(train_ids) + ("\n" if train_ids else ""), encoding="utf-8"
    )
    (out_dir / "val.txt").write_text(
        "\n".join(val_ids) + ("\n" if val_ids else ""), encoding="utf-8"
    )

    stats = {
        "total_scanned": len(screen_paths) + skipped_eval + skipped_non_day,
        "skipped_eval": skipped_eval,
        "skipped_non_day": skipped_non_day,
        "kept_both_red": counts["both_red"],
        "kept_fitted": counts["fitted"],
        "rejected_fit": counts["rejected"],
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        **agg_stats,
    }
    (out_dir / "pseudo_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log.info(f"Wrote {len(records)} pseudo-labelled field records to <{out_dir}> ({stats})")
    return stats


@hydra.main(config_path=_CONFIG_DIR, config_name="pseudo_label_field.yaml")
def main(cfg: DictConfig) -> None:
    """Main CLI entry point for `pseudo_label_field`."""
    run_pseudo_label_field(cfg)


if __name__ == "__main__":
    main()
