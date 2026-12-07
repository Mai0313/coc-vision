"""Tests for isometric field geometry, mask encoding, and lattice fitting."""

from __future__ import annotations

import numpy as np
import pytest

from coc_vision.models.components.field_geometry import (
    MASK_NEG,
    MASK_POS,
    MAP_TILES,
    BUILD_INSET,
    MASK_IGNORE,
    FIELD_CHANNELS,
    FieldLattice,
    decode_field_mask,
    encode_field_mask,
    fit_lattice_from_mask,
    red_line_boundary_metrics,
)


def test_lattice_roundtrip_and_corners() -> None:
    """Verify coordinate transforms, center property, and diamond corners."""
    lat = FieldLattice.from_center(cx=805.0, cy=432.5, period=20.2)
    assert lat.center == pytest.approx((805.0, 432.5), abs=1e-6)
    assert lat.tile_width == pytest.approx(20.2 / 0.75, abs=1e-6)

    for i, j in ((0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0), (17.3, 31.8)):
        x, y = lat.at(i, j)
        ri, rj = lat.tile_of(x, y)
        assert ri == pytest.approx(i, abs=1e-6)
        assert rj == pytest.approx(j, abs=1e-6)

    mc = lat.map_corners()
    assert mc["left"] == pytest.approx(lat.at(0.0, 0.0), abs=1e-6)
    assert mc["top"] == pytest.approx(lat.at(MAP_TILES, 0.0), abs=1e-6)
    assert mc["right"] == pytest.approx(lat.at(MAP_TILES, MAP_TILES), abs=1e-6)
    assert mc["bottom"] == pytest.approx(lat.at(0.0, MAP_TILES), abs=1e-6)

    bc = lat.buildable_corners()
    assert bc["left"] == pytest.approx(lat.at(BUILD_INSET, BUILD_INSET), abs=1e-6)
    assert bc["right"] == pytest.approx(
        lat.at(MAP_TILES - BUILD_INSET, MAP_TILES - BUILD_INSET), abs=1e-6
    )

    errs = lat.corner_errors(lat)
    assert errs["max"] == pytest.approx(0.0, abs=1e-9)
    assert errs["period_err"] == pytest.approx(0.0, abs=1e-9)
    assert errs["center_err"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("out_hw", [(144, 256), (288, 512)])
@pytest.mark.parametrize(
    ("cx", "cy", "period"),
    [
        (800.0, 440.0, 20.0),
        (760.0, 390.0, 21.8),  # top corner clipped off-frame
        (845.0, 505.0, 22.4),  # bottom corner clipped off-frame
        (680.0, 360.0, 18.4),  # top clipped + shifted left
    ],
)
def test_fit_lattice_from_mask_accuracy(
    out_hw: tuple[int, int], cx: float, cy: float, period: float
) -> None:
    """Recover ground-truth lattice to < 1.0 px even when Top/Bottom corners clip."""
    gt = FieldLattice.from_center(cx=cx, cy=cy, period=period)
    mask = gt.render_diamond_mask(out_hw).astype(np.float32)

    # Add a small disconnected false-positive blob outside the diamond.
    mask[4:10, 4:10] = 1.0

    fitted, diag = fit_lattice_from_mask(mask)
    assert fitted is not None
    assert diag["edges_found"] >= 3.0
    assert diag["fit_iou"] > 0.98

    errs = fitted.corner_errors(gt)
    assert errs["center_err"] < 1.0
    assert errs["max"] < 1.0
    assert errs["period_err"] < 0.05


def test_fit_lattice_rejects_empty_and_invalid_period() -> None:
    """Return None when mask has no foreground or invalid period."""
    empty = np.zeros((144, 256), dtype=np.float32)
    fitted, diag = fit_lattice_from_mask(empty)
    assert fitted is None
    assert diag["edges_found"] == 0.0

    tiny = FieldLattice.from_center(800.0, 450.0, period=6.0)
    mask = tiny.render_diamond_mask((144, 256)).astype(np.float32)
    fitted_small, _ = fit_lattice_from_mask(mask)
    assert fitted_small is None


def test_encode_decode_field_mask() -> None:
    """Verify encode/decode round-trip for binary and ignore-valued masks."""
    assert FIELD_CHANNELS == ("playable", "no_deploy", "wall")
    p = np.array([[True, False], [True, False]], dtype=bool)
    no_dep = np.array([[MASK_POS, MASK_IGNORE], [MASK_NEG, MASK_POS]], dtype=np.uint8)
    w = np.array([[MASK_IGNORE, MASK_NEG], [MASK_POS, MASK_NEG]], dtype=np.uint8)

    rgb = encode_field_mask(p, no_dep, w)
    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8

    targets, valid = decode_field_mask(rgb)
    assert targets.shape == (3, 2, 2)
    assert valid.shape == (3, 2, 2)
    assert targets.dtype == np.float32
    assert valid.dtype == np.float32

    np.testing.assert_allclose(targets[0], [[1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(valid[0], [[1.0, 1.0], [1.0, 1.0]])
    np.testing.assert_allclose(targets[1], [[1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(valid[1], [[1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(targets[2], [[0.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(valid[2], [[0.0, 1.0], [1.0, 1.0]])


def test_red_line_boundary_metrics() -> None:
    """Verify red line detection, HUD exclusion, and boundary hit rate."""
    rgb = np.zeros((900, 1600, 3), dtype=np.uint8)
    pred = np.zeros((288, 512), dtype=np.float32)
    pred[60:120, 150:250] = 1.0

    # Paint a red line right on the top boundary of the predicted region (row 60 -> y ~ 189).
    y_line = round(60.5 * 900 / 288)
    rgb[y_line - 1 : y_line + 1, 500:750, 0] = 230
    rgb[y_line - 1 : y_line + 1, 500:750, 1] = 30
    rgb[y_line - 1 : y_line + 1, 500:750, 2] = 30

    # Paint red pixels inside the HUD band (y >= 727) and Next-button panel, plus a solid red roof.
    rgb[800:820, 400:600, 0] = 240
    rgb[600:602, 1380:1500, 0] = 240
    rgb[260:290, 600:630, 0] = 230
    rgb[260:290, 600:630, 1] = 30
    rgb[260:290, 600:630, 2] = 30

    metrics = red_line_boundary_metrics(rgb, pred)
    assert metrics["red_pixels"] > 0.0
    assert metrics["red_pixels"] < 1000.0
    assert metrics["boundary_hit_rate"] > 0.95
    assert metrics["mean_dist_px"] < 4.0
