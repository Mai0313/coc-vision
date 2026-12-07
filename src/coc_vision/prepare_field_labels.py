"""Prepare real-lattice field segmentation labels and eval masks from raw lattice JSONs."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
import hashlib
from pathlib import Path

from PIL import Image
import hydra
import numpy as np

from coc_vision.utils import RankedLogger, setup_project_root
from coc_vision.models.components.field_geometry import (
    MASK_IGNORE,
    FIELD_CHANNELS,
    FieldLattice,
    encode_field_mask,
)

if TYPE_CHECKING:
    from omegaconf import DictConfig

_PROJECT_ROOT = setup_project_root(__file__)
_CONFIG_DIR = str(_PROJECT_ROOT / "configs")
log = RankedLogger(__name__, rank_zero_only=True)

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg"})
_VAL_ATTACK_SOURCES = frozenset({"20261206_attack_farming", "20261207_attack_farming"})


def _sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_coc_relpath(raw_path: str, coc_data_dir: Path) -> str | None:
    """Resolve a recorded frame path to a relative path under ``coc_data_dir``."""
    p = Path(raw_path)
    try:
        return p.resolve().relative_to(coc_data_dir.resolve()).as_posix()
    except (ValueError, OSError):
        pass
    norm = raw_path.replace("\\", "/")
    for marker in ("raw/screens/", "eval/"):
        if marker in norm:
            return marker + norm.split(marker, 1)[1]
    return None


def _collect_eval_signatures(eval_dir: Path) -> tuple[set[str], set[str]]:
    """Collect filenames and SHA-256 hashes of all image files under ``eval_dir``."""
    names: set[str] = set()
    hashes: set[str] = set()
    if not eval_dir.is_dir():
        return names, hashes
    for p in eval_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
            names.add(p.name)
            hashes.add(_sha256(p))
    return names, hashes


def _parse_lattice_entry(entry: dict[str, Any]) -> tuple[FieldLattice | None, str]:
    """Return ``(lattice, anchor_tag)`` for a raw lattice JSON frame entry."""
    outcome = str(entry.get("outcome", ""))
    if outcome != "fitted":
        return None, outcome or "failed"
    found = (entry.get("fit") or {}).get("found")
    if not isinstance(found, dict):
        return None, "failed"
    ai = str(found.get("anchor_i", ""))
    aj = str(found.get("anchor_j", ""))
    anchor = "both_red" if ai == "red_line" and aj == "red_line" else f"{ai}+{aj}"
    lattice = FieldLattice(
        period=float(found["period"]), u0=float(found["u0"]), v0=float(found["v0"])
    )
    return lattice, anchor


def _write_mask_png(
    out_path: Path, lattice: FieldLattice | None, mask_hw: tuple[int, int]
) -> None:
    """Write a ``(H, W, 3)`` field mask PNG with ``G=128, B=128`` ignore channels."""
    ignore = np.full(mask_hw, MASK_IGNORE, dtype=np.uint8)
    if lattice is None:
        rgb = encode_field_mask(ignore, ignore, ignore)
    else:
        playable = lattice.render_diamond_mask(mask_hw)
        rgb = encode_field_mask(playable, ignore, ignore)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(out_path, "PNG")


def _write_labels_json(out_dir: Path, records: list[dict[str, Any]]) -> None:
    """Write ``labels.json`` in the unified field segmentation schema."""
    payload = {
        "version": 1,
        "channels": list(FIELD_CHANNELS),
        "image_root": ".",
        "mask_root": "masks",
        "records": records,
    }
    (out_dir / "labels.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_eval_field(
    eval_json: Path, coc_data_dir: Path, out_dir: Path, mask_hw: tuple[int, int]
) -> dict[str, int]:
    """Build ``eval/field/`` from ``20261207_eval_existing.json`` without copying images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    frames = json.loads(eval_json.read_text(encoding="utf-8")).get("frames", [])
    records: list[dict[str, Any]] = []
    hard_ids: list[str] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()

    for entry in frames:
        if str(entry.get("outcome", "")) == "night" or str(entry.get("world", "")) == "night":
            continue
        lattice, anchor = _parse_lattice_entry(entry)
        if anchor != "both_red" and lattice is not None:
            # Keep only both_red and day open_period/failed entries in eval/field.
            continue
        rel = _resolve_coc_relpath(str(entry["path"]), coc_data_dir)
        src_path = (coc_data_dir / rel) if rel is not None else None
        if rel is None or src_path is None or not src_path.is_file():
            continue
        digest = _sha256(src_path)
        if digest in seen_hashes:
            continue
        source = Path(rel).parts[1] if len(Path(rel).parts) > 1 else "eval"
        rec_id = f"{source}__{src_path.stem}"
        if rec_id in seen_ids:
            continue
        seen_ids.add(rec_id)
        seen_hashes.add(digest)

        mask_name = f"{rec_id}.png"
        _write_mask_png(masks_dir / mask_name, lattice, mask_hw)
        records.append({
            "id": rec_id,
            "image": rel,
            "mask": mask_name,
            "lattice": (
                {
                    "period": round(lattice.period, 4),
                    "u0": round(lattice.u0, 4),
                    "v0": round(lattice.v0, 4),
                }
                if lattice is not None
                else None
            ),
            "has_red_line": anchor == "both_red",
            "anchor": anchor,
            "source": source,
        })
        if lattice is None:
            hard_ids.append(rec_id)

    _write_labels_json(out_dir, records)
    (out_dir / "hard_ids.txt").write_text(
        "\n".join(hard_ids) + ("\n" if hard_ids else ""), encoding="utf-8"
    )
    return {"total": len(records), "hard": len(hard_ids)}


def _stratified_scout_sample(scout_records: list[dict[str, Any]], k: int) -> set[str]:
    """Deterministically pick ``k`` evenly spaced scout record IDs across sources."""
    if k <= 0 or not scout_records:
        return set()
    ordered = sorted(scout_records, key=lambda r: (str(r["source"]), str(r["id"])))
    if len(ordered) <= k:
        return {str(r["id"]) for r in ordered}
    indices = np.linspace(0, len(ordered) - 1, num=k, dtype=int)
    return {str(ordered[int(i)]["id"]) for i in indices}


def build_train_field_labels(
    lattice_jsons: list[Path],
    coc_data_dir: Path,
    out_dir: Path,
    mask_hw: tuple[int, int],
    val_scout_count: int = 40,
) -> dict[str, int]:
    """Build ``labels/<name>/`` from raw lattice JSONs, excluding eval and scout tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    eval_names, eval_hashes = _collect_eval_signatures(coc_data_dir / "eval")
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()

    for json_path in lattice_jsons:
        if not json_path.is_file():
            continue
        frames = json.loads(json_path.read_text(encoding="utf-8")).get("frames", [])
        for entry in frames:
            lattice, anchor = _parse_lattice_entry(entry)
            if anchor != "both_red" or lattice is None:
                continue
            rel = _resolve_coc_relpath(str(entry["path"]), coc_data_dir)
            if rel is None or "20261129_scout_tests" in rel:
                continue
            src_path = coc_data_dir / rel
            if not src_path.is_file():
                continue
            digest = _sha256(src_path)
            if src_path.name in eval_names or digest in eval_hashes or digest in seen_hashes:
                continue
            parts = Path(rel).parts
            source = parts[2] if len(parts) > 2 and parts[0] == "raw" else parts[0]
            rec_id = f"{source}__{src_path.stem}"
            if rec_id in seen_ids:
                continue
            seen_ids.add(rec_id)
            seen_hashes.add(digest)

            mask_name = f"{rec_id}.png"
            _write_mask_png(masks_dir / mask_name, lattice, mask_hw)
            records.append({
                "id": rec_id,
                "image": rel,
                "mask": mask_name,
                "lattice": {
                    "period": round(lattice.period, 4),
                    "u0": round(lattice.u0, 4),
                    "v0": round(lattice.v0, 4),
                },
                "has_red_line": True,
                "anchor": "both_red",
                "source": source,
            })

    val_ids: set[str] = {str(r["id"]) for r in records if str(r["source"]) in _VAL_ATTACK_SOURCES}
    scout_candidates = [
        r for r in records if str(r["id"]) not in val_ids and "scout" in str(r["source"]).lower()
    ]
    val_ids |= _stratified_scout_sample(scout_candidates, val_scout_count)

    train_ids = [str(r["id"]) for r in records if str(r["id"]) not in val_ids]
    val_list = [str(r["id"]) for r in records if str(r["id"]) in val_ids]

    _write_labels_json(out_dir, records)
    (out_dir / "train.txt").write_text(
        "\n".join(train_ids) + ("\n" if train_ids else ""), encoding="utf-8"
    )
    (out_dir / "val.txt").write_text(
        "\n".join(val_list) + ("\n" if val_list else ""), encoding="utf-8"
    )
    return {"total": len(records), "train": len(train_ids), "val": len(val_list)}


def prepare_field_labels(cfg: DictConfig) -> dict[str, dict[str, int]]:
    """Run both eval and train/val real-lattice label preparation from ``cfg``."""
    coc_data_dir = Path(cfg.paths.coc_data_dir)
    mask_hw = (int(cfg.mask_size[0]), int(cfg.mask_size[1]))

    eval_stats = build_eval_field(
        eval_json=Path(cfg.eval_json),
        coc_data_dir=coc_data_dir,
        out_dir=Path(cfg.eval_out_dir),
        mask_hw=mask_hw,
    )
    train_stats = build_train_field_labels(
        lattice_jsons=[Path(p) for p in cfg.train_jsons],
        coc_data_dir=coc_data_dir,
        out_dir=Path(cfg.train_out_dir),
        mask_hw=mask_hw,
        val_scout_count=int(cfg.val_scout_count),
    )
    return {"eval": eval_stats, "train": train_stats}


@hydra.main(config_path=_CONFIG_DIR, config_name="prepare_field_labels.yaml", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint for preparing real-lattice field labels."""
    stats = prepare_field_labels(cfg)
    log.info(f"Prepared field labels: {stats}")


if __name__ == "__main__":
    main()
