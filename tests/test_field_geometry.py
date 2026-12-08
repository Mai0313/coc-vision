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
    HUD_BUTTON_BOXES,
    FieldLattice,
    decode_field_mask,
    encode_field_mask,
    detect_hud_buttons,
    filter_iso_red_stroke,
    fit_lattice_from_mask,
    render_hud_button_mask,
    classify_no_deploy_holes,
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


def _paint_pill(
    rgb: np.ndarray,
    box: tuple[int, int, int, int],
    inner_color: tuple[int, int, int],
    *,
    with_border: bool = True,
) -> None:
    """Paint a synthetic HUD pill button into ``rgb`` for testing."""
    x0, y0, x1, y1 = box
    rgb[y0:y1, x0:x1] = inner_color
    if with_border:
        rgb[y0 : y0 + 4, x0:x1] = (20, 20, 20)
        rgb[y1 - 4 : y1, x0:x1] = (20, 20, 20)


def test_detect_hud_buttons_and_render_mask() -> None:
    """Verify HUD pill detection, scale invariance, border guard, and mask rendering."""
    rgb = np.full((900, 1600, 3), (80, 140, 60), dtype=np.uint8)
    _paint_pill(rgb, HUD_BUTTON_BOXES["end_battle"], (220, 40, 40))
    _paint_pill(rgb, HUD_BUTTON_BOXES["boost_army"], (140, 90, 230))
    _paint_pill(rgb, HUD_BUTTON_BOXES["boost_hero"], (140, 90, 230))
    _paint_pill(rgb, HUD_BUTTON_BOXES["next_btn"], (235, 150, 30))

    detected = detect_hud_buttons(rgb)
    assert detected == {
        "end_battle": True,
        "boost_army": True,
        "boost_hero": True,
        "next_btn": True,
    }

    # Verify resized input also works.
    small = rgb[::2, ::2]
    assert detect_hud_buttons(small) == detected

    # Drop boost_hero and next_btn, and paint purple without dark border on boost_army.
    rgb[
        HUD_BUTTON_BOXES["boost_hero"][1] : HUD_BUTTON_BOXES["boost_hero"][3],
        HUD_BUTTON_BOXES["boost_hero"][0] : HUD_BUTTON_BOXES["boost_hero"][2],
    ] = (80, 140, 60)
    rgb[
        HUD_BUTTON_BOXES["next_btn"][1] : HUD_BUTTON_BOXES["next_btn"][3],
        HUD_BUTTON_BOXES["next_btn"][0] : HUD_BUTTON_BOXES["next_btn"][2],
    ] = (80, 140, 60)
    _paint_pill(rgb, HUD_BUTTON_BOXES["boost_army"], (140, 90, 230), with_border=False)

    partial = detect_hud_buttons(rgb)
    assert partial == {
        "end_battle": True,
        "boost_army": False,
        "boost_hero": False,
        "next_btn": False,
    }

    mask = render_hud_button_mask(partial, (288, 512))
    assert mask.shape == (288, 512)
    assert mask.dtype == np.bool_
    assert mask[210, 35]
    assert not mask[210, 110]
    assert not mask[200, 460]

    mask_hd = render_hud_button_mask({"end_battle": True, "next_btn": True}, (576, 1024))
    assert mask_hd.shape == (576, 1024)
    assert mask_hd[425, 70]
    assert mask_hd[400, 920]
    assert not mask_hd[425, 220]


def test_filter_iso_red_stroke() -> None:
    """Verify isometric +-0.75 orientation filter preserves CoC slopes and drops clutter."""
    mask = np.zeros((120, 160), dtype=bool)
    for dx in range(41):
        mask[30 + round(0.75 * dx), 20 + dx] = True
        mask[80 - round(0.75 * dx), 80 + dx] = True

    # Non-isometric clutter: isolated 2x2 dot and horizontal bar.
    mask[15:17, 130:132] = True
    mask[105, 20:35] = True

    filtered = filter_iso_red_stroke(mask)
    assert filtered[30:62, 20:61].sum() > 30
    assert filtered[50:81, 80:121].sum() > 30
    assert not filtered[15:17, 130:132].any()
    assert not filtered[105, 20:35].any()


def test_classify_no_deploy_holes() -> None:
    """Verify real red-outlined holes are kept while dark/flower false holes are flagged."""
    hm, wm = 288, 512
    rgb = np.full((900, 1600, 3), (80, 140, 60), dtype=np.uint8)
    bounds = np.zeros((hm, wm), dtype=bool)
    bounds[40:230, 80:430] = True
    nd_mask = bounds.copy()

    # 1. Real diamond hole centered at (cx=600, cy=360) with isometric +-0.75 red outline.
    lat = FieldLattice.from_center(800.0, 450.0, 20.0)
    xs = (np.arange(wm, dtype=np.float64) + 0.5) * (1600 / wm)
    ys = (np.arange(hm, dtype=np.float64) + 0.5) * (900 / hm)
    u = ys[:, None] - 0.75 * xs[None, :]
    v = ys[:, None] + 0.75 * xs[None, :]
    ti = (lat.u0 - u) / lat.period
    tj = (v - lat.v0) / lat.period
    real_hole_m = (ti >= 12.0) & (ti <= 16.0) & (tj >= 12.0) & (tj <= 16.0)
    nd_mask[real_hole_m] = False

    # Paint matching isometric red outline on 1600x900 screen_rgb around tile [12, 16]^2.
    for s in np.linspace(12.0, 16.0, 400):
        for pi, pj in ((12.0, s), (16.0, s), (s, 12.0), (s, 16.0)):
            px, py = lat.at(pi, pj)
            rgb[round(py), round(px)] = (230, 30, 30)

    # 2. False dark hole (no red outline, ~10x10 mask px < 2500 screen px).
    nd_mask[140:150, 300:310] = False

    # 3. False hole with a tiny 3x3 red flower dot inside (~8x10 mask px < 2500 screen px).
    nd_mask[100:108, 330:340] = False
    rgb[325:328, 1045:1048] = (230, 30, 30)

    # 4. Exterior gap touching bounds edge (must not be classified as an interior hole).
    nd_mask[40:55, 200:220] = False

    false_m, ambig_m, stats = classify_no_deploy_holes(rgb, nd_mask, bounds)
    assert stats["real_holes"] == 1
    assert stats["false_holes"] == 2
    assert stats["ambiguous_holes"] == 0
    assert not false_m[real_hole_m].any()
    assert not ambig_m.any()
    assert false_m[145, 305]
    assert false_m[104, 335]
    assert not false_m[45, 210]


def test_classify_large_courtyard_is_ambiguous() -> None:
    """Verify enclosed courtyards > max_false_hole_area without red stroke become ambiguous."""
    hm, wm = 288, 512
    rgb = np.full((900, 1600, 3), (80, 140, 60), dtype=np.uint8)
    bounds = np.zeros((hm, wm), dtype=bool)
    bounds[30:240, 60:450] = True
    nd_mask = bounds.copy()

    # Giant enclosed courtyard (~60x60 mask px = ~35,000 screen px > 2500) with no red stroke.
    nd_mask[80:140, 200:260] = False

    false_m, ambig_m, stats = classify_no_deploy_holes(rgb, nd_mask, bounds)
    assert stats["real_holes"] == 0
    assert stats["false_holes"] == 0
    assert stats["ambiguous_holes"] == 1
    assert not false_m.any()
    assert ambig_m[110, 230]


def test_classify_holes_absent_bottom_hud_top_panel_resizing_and_red_off() -> None:
    """Verify lower-left real hole, top-panel ambiguity, 576x1024 scaling, and red-OFF skip."""
    hm, wm = 288, 512
    lat = FieldLattice.from_center(800.0, 450.0, 20.0)
    xs = (np.arange(wm, dtype=np.float64) + 0.5) * (1600 / wm)
    ys = (np.arange(hm, dtype=np.float64) + 0.5) * (900 / hm)
    u = ys[:, None] - 0.75 * xs[None, :]
    v = ys[:, None] + 0.75 * xs[None, :]
    ti = (lat.u0 - u) / lat.period
    tj = (v - lat.v0) / lat.period

    # (a) Real 3x3 hole at tiles [7, 10] x [29, 32] (~screen (653, 670), under absent boost_hero).
    rgb = np.full((900, 1600, 3), (80, 140, 60), dtype=np.uint8)
    bounds = np.zeros((hm, wm), dtype=bool)
    bounds[150:230, 140:280] = True
    nd_mask = bounds.copy()
    real_hole = (ti >= 7.0) & (ti <= 10.0) & (tj >= 29.0) & (tj <= 32.0)
    nd_mask[real_hole] = False
    for s in np.linspace(7.0, 10.0, 400):
        for pi, pj in ((s, 29.0), (s, 32.0)):
            px, py = lat.at(pi, pj)
            rgb[round(py), round(px)] = (230, 30, 30)
    for s in np.linspace(29.0, 32.0, 400):
        for pi, pj in ((7.0, s), (10.0, s)):
            px, py = lat.at(pi, pj)
            rgb[round(py), round(px)] = (230, 30, 30)

    hud_mask = render_hud_button_mask({"end_battle": True}, (hm, wm))
    false_m, _ambig_m, stats = classify_no_deploy_holes(rgb, nd_mask, bounds, hud_mask=hud_mask)
    assert stats["real_holes"] == 1
    assert stats["false_holes"] == 0
    assert not false_m[real_hole].any()

    # (b) Non-1600x900 (576x1024) input gives consistent real-hole classification.
    rgb_1024 = np.full((576, 1024, 3), (80, 140, 60), dtype=np.uint8)
    for s in np.linspace(7.0, 10.0, 400):
        for pi, pj in ((s, 29.0), (s, 32.0)):
            px, py = lat.at(pi, pj)
            rgb_1024[round(py * 576 / 900), round(px * 1024 / 1600)] = (230, 30, 30)
    for s in np.linspace(29.0, 32.0, 400):
        for pi, pj in ((7.0, s), (10.0, s)):
            px, py = lat.at(pi, pj)
            rgb_1024[round(py * 576 / 900), round(px * 1024 / 1600)] = (230, 30, 30)
    false_1024, _, stats_1024 = classify_no_deploy_holes(
        rgb_1024, nd_mask, bounds, hud_mask=hud_mask
    )
    assert stats_1024["real_holes"] == 1
    assert stats_1024["false_holes"] == 0
    assert not false_1024[real_hole].any()

    # (c) Hole overlapping _TOP_UI_PANELS becomes ambiguous, not false.
    bounds_top = np.zeros((hm, wm), dtype=bool)
    bounds_top[10:80, 50:150] = True
    nd_top = bounds_top.copy()
    nd_top[25:35, 95:105] = False
    false_top, ambig_top, stats_top = classify_no_deploy_holes(rgb, nd_top, bounds_top)
    assert stats_top["ambiguous_holes"] == 1
    assert stats_top["false_holes"] == 0
    assert not false_top.any()
    assert ambig_top[30, 100]

    # (d) min_boundary_red_px skips closing on a red-line-OFF screen.
    green = np.full((900, 1600, 3), (80, 140, 60), dtype=np.uint8)
    false_off, ambig_off, stats_off = classify_no_deploy_holes(
        green, nd_mask, bounds, hud_mask=hud_mask, min_boundary_red_px=100
    )
    assert stats_off == {
        "real_holes": 0,
        "false_holes": 0,
        "ambiguous_holes": 0,
        "real_hole_px": 0,
        "false_hole_px": 0,
        "ambiguous_hole_px": 0,
    }
    assert not false_off.any()
    assert not ambig_off.any()
