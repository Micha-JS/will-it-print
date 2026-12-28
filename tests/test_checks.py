"""Each check against a shape whose right answer is known by construction."""
from __future__ import annotations

import math

import numpy as np
import pytest

from will_it_print import (
    check_manifold,
    check_overhang,
    check_wall,
    find_bridges,
    lint,
    profiles,
    read_stl,
    shapes,
    write_stl,
)
from will_it_print.lint import spot_hint, thin_severity
from will_it_print.mesh import Mesh
from will_it_print.wall import closest_points, refine

# --- manifold ------------------------------------------------------------------------

def test_box_is_watertight():
    r = check_manifold(shapes.box((10, 20, 30)))
    assert r.watertight and r.shells == 1 and r.degenerate == 0
    assert r.volume_mm3 == pytest.approx(6000.0)


def test_hole_is_found():
    t = shapes.box().tris
    r = check_manifold(Mesh(t[1:]))
    assert not r.watertight and r.open_edges == 3


def test_flipped_triangle_is_found():
    t = shapes.box().tris.copy()
    t[0] = t[0, ::-1]
    r = check_manifold(Mesh(t))
    assert r.flipped_edges == 3 and r.open_edges == 0


def test_inside_out_has_negative_volume():
    r = check_manifold(Mesh(shapes.box().tris[:, ::-1]))
    assert r.watertight and r.volume_mm3 < 0


def test_two_touching_boxes_share_edges_three_ways():
    a = shapes.box((10, 10, 10)).tris
    b = shapes.box((10, 10, 10), (10, 0, 0)).tris
    r = check_manifold(Mesh(np.concatenate([a, b])))
    assert not r.watertight


def test_revolved_shapes_are_watertight():
    for m in (shapes.tube(), shapes.pot()):
        r = check_manifold(m)
        assert r.watertight and r.shells == 1 and r.volume_mm3 > 0, r


def test_hollow_box_has_two_shells():
    r = check_manifold(shapes.hollow_box((20, 20, 20), 1.0))
    assert r.watertight and r.shells == 2
    assert r.volume_mm3 == pytest.approx(20 ** 3 - 18 ** 3)


# --- overhang ------------------------------------------------------------------------

def _leaning_prism(deg: float, h: float = 10.0):
    """A prism whose right face leans out at ``deg`` from vertical: its underside IS that
    face, so it is the only down-facing area off the bed."""
    off = h * math.tan(math.radians(deg))
    return shapes.extrude([(0, 0), (10, 0), (10 + off, h), (0, h)], 10.0)


@pytest.mark.parametrize("deg", [20.0, 44.0, 50.0, 70.0])
def test_overhang_angle_is_from_vertical(deg):
    r = check_overhang(_leaning_prism(deg), 45.0)
    assert r.steepest_deg == pytest.approx(deg, abs=1e-6)
    face = 10.0 * 10.0 / math.cos(math.radians(deg))
    assert r.down_area_mm2 == pytest.approx(face)
    assert r.steep_area_mm2 == pytest.approx(face if deg > 45 else 0.0)
    assert r.bed_area_mm2 == pytest.approx(100.0)


def test_box_has_no_overhang_and_full_bed():
    r = check_overhang(shapes.box((10, 20, 5)), 45.0)
    assert r.down_area_mm2 == 0.0 and r.bed_area_mm2 == pytest.approx(200.0)


def test_floating_ceiling_is_ninety_degrees():
    # a box lifted off the bed by another narrower box: the lip's underside is 90°
    base = shapes.box((4, 4, 5), (3, 3, 0)).tris
    top = shapes.box((10, 10, 2), (0, 0, 5)).tris
    r = check_overhang(Mesh(np.concatenate([base, top])), 45.0)
    assert r.steepest_deg == pytest.approx(90.0)


# --- bridges ---------------------------------------------------------------------------

def test_prism_closes_a_concave_outline():
    r = check_manifold(shapes.bridge_block(span=20, depth=10, height=10, pillar=5, deck=3))
    assert r.watertight and r.shells == 1
    assert r.volume_mm3 == pytest.approx((30 * 13 - 20 * 10) * 10)


@pytest.mark.parametrize("span", [12.0, 20.0, 70.0])
def test_deck_between_pillars_is_a_bridge_of_its_span(span):
    b = find_bridges(shapes.bridge_block(span=span, depth=10))
    assert len(b.bridges) == 1
    assert b.bridges[0].span_mm == pytest.approx(span)
    assert b.bridges[0].area_mm2 == pytest.approx(span * 10)
    assert b.bridges[0].loose_mm2 == pytest.approx(0.0)


def test_ledge_held_on_one_side_is_no_bridge():
    m = shapes.ledge(reach=20, depth=10)
    assert find_bridges(m).bridges == []
    r = check_overhang(m, 45.0, bridge_max_mm=58.0)
    assert r.steep_area_mm2 == pytest.approx(200.0) and r.steepest_deg == pytest.approx(90.0)


def test_crossing_strips_find_what_testing_every_edge_finds(monkeypatch):
    from will_it_print import bridge
    rng = np.random.default_rng(1)
    for trial in range(12):
        n = int(rng.integers(3, 60))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        v = np.c_[np.cos(ang), np.sin(ang)] * rng.uniform(5, 40, n)[:, None]
        p = rng.uniform(-40, 40, (400, 2))
        if trial % 2:                       # points and corners on shared lines
            v, p = np.round(v), np.round(p)
        a, b, held = v, np.roll(v, -1, axis=0), rng.random(n) < 0.7
        monkeypatch.setattr(bridge, "_DIRECT", 10**12)
        direct = bridge._crossings(p, a, b, held)
        monkeypatch.setattr(bridge, "_DIRECT", 0)
        strips = bridge._crossings(p, a, b, held)
        assert np.array_equal(np.isinf(direct), np.isinf(strips))
        assert np.allclose(direct[np.isfinite(direct)], strips[np.isfinite(strips)])


def test_bridge_is_taken_out_of_the_overhang():
    m = shapes.bridge_block(span=20, depth=10)
    raw = check_overhang(m, 45.0)
    assert raw.steep_area_mm2 == pytest.approx(200.0) and raw.bridges == []
    r = check_overhang(m, 45.0, bridge_max_mm=58.0)
    assert r.steep_area_mm2 == pytest.approx(0.0) and r.steepest_deg == 0.0
    assert r.bridged_area_mm2 == pytest.approx(200.0)
    assert r.band_area_mm2 == raw.band_area_mm2          # the bands stay raw geometry


def test_deck_that_also_sticks_out_bridges_only_between_the_pillars():
    # pillars at 0-5 and 25-30, the deck runs on to x = 38: 8 mm of ledge past the right one
    m = shapes.prism([(0, 0), (5, 0), (5, 10), (25, 10), (25, 0), (30, 0), (30, 10),
                      (38, 10), (38, 13), (0, 13)], 10.0)
    r = check_overhang(m, 45.0, bridge_max_mm=58.0)
    assert [b.span_mm for b in r.bridges] == pytest.approx([20.0])
    assert r.steep_area_mm2 == pytest.approx(80.0)


def test_round_ceiling_spans_its_diameter():
    # an upside-down cup: the inside of its top is a disc held all round by the wall
    cup = shapes.revolve([(15, 0), (17, 0), (17, 30), (0, 30), (0, 28), (15, 28)], 96)
    b = find_bridges(cup)
    assert len(b.bridges) == 1
    assert b.bridges[0].span_mm == pytest.approx(30.0, abs=0.1)


def test_void_ceiling_is_a_bridge():
    b = find_bridges(shapes.hollow_box((20, 20, 20), 1.0))
    assert [x.span_mm for x in b.bridges] == pytest.approx([18.0])


def test_lint_long_bridge_warns_short_one_informs():
    prof = profiles.load("p1s-petg")
    short = lint(shapes.bridge_block(span=20, depth=10), prof, wall=False)
    assert short.ok
    assert {(f.severity, f.check) for f in short.findings} >= {("info", "bridge")}
    assert "overhang" not in {f.check for f in short.findings}
    long = lint(shapes.bridge_block(span=70, depth=10), prof, wall=False)
    assert ("warning", "bridge") in {(f.severity, f.check) for f in long.findings}
    assert "70 mm" in next(f.message for f in long.findings if f.check == "bridge")


# --- overhang spots -------------------------------------------------------------------

def _t_shape(reach: float = 10.0):
    """A post with a deck sticking out ``reach`` to BOTH sides: two separate spots."""
    return shapes.prism([(reach, 0), (reach + 5, 0), (reach + 5, 10), (2 * reach + 5, 10),
                         (2 * reach + 5, 13), (0, 13), (0, 10), (reach, 10)], 10.0)


def test_ledge_is_one_spot_that_sticks_out_its_reach():
    r = check_overhang(shapes.ledge(reach=20, depth=10), 45.0, bridge_max_mm=58.0)
    [i] = r.islands
    assert i.area_mm2 == pytest.approx(200.0) and i.reach_mm == pytest.approx(20.0)
    assert i.steepest_deg == pytest.approx(90.0) and i.z_mm == pytest.approx(10.0)
    assert (r.island >= 0).sum() == 2                # the two triangles of the underside


def test_t_shape_has_two_spots():
    r = check_overhang(_t_shape(10.0), 45.0, bridge_max_mm=58.0)
    assert [i.area_mm2 for i in r.islands] == pytest.approx([100.0, 100.0])
    assert [i.reach_mm for i in r.islands] == pytest.approx([10.0, 10.0])


def test_bridge_with_a_ledge_leaves_only_the_ledge():
    m = shapes.prism([(0, 0), (5, 0), (5, 10), (25, 10), (25, 0), (30, 0), (30, 10),
                      (38, 10), (38, 13), (0, 13)], 10.0)
    [i] = check_overhang(m, 45.0, bridge_max_mm=58.0).islands
    assert i.area_mm2 == pytest.approx(80.0) and i.reach_mm == pytest.approx(8.0)


def test_pot_lip_is_one_spot():
    r = check_overhang(shapes.pot(wall=0.9, lip=4.0), 45.0, bridge_max_mm=58.0)
    [i] = r.islands
    assert i.reach_mm == pytest.approx(4.0, abs=0.01)
    assert i.area_mm2 == pytest.approx(r.steep_area_mm2)


def test_lint_lists_spots_and_waves_tiny_ones_through():
    prof = profiles.load("p1s-petg")
    r = lint(_t_shape(10.0), prof, wall=False)
    spots = [f for f in r.findings if f.check == "overhang"]
    assert len(spots) == 2 and all(f.severity == "warning" for f in spots)
    assert spots[0].message.startswith("spot 1:")
    assert "ledge sticking out 10.0 mm" in spots[0].message
    tiny = lint(shapes.ledge(reach=1.0, depth=1.0), prof, wall=False)   # 1 mm² underside
    assert [(f.severity, f.check) for f in tiny.findings
            if f.check == "overhang"] == [("info", "overhang")]


def test_profile_without_new_fields_still_loads(tmp_path):
    text = profiles.resources.files("will_it_print.profiles").joinpath("p1s-petg.toml")
    lines = [ln for ln in text.read_text().splitlines() if "min_overhang_mm2" not in ln]
    f = tmp_path / "old.toml"
    f.write_text("\n".join(lines))
    assert profiles.load(str(f)).min_overhang_mm2 == 2.0


# --- wall ----------------------------------------------------------------------------

@pytest.mark.parametrize("wall", [0.6, 1.0, 1.5])
def test_hollow_box_wall(wall):
    r = check_wall(shapes.hollow_box((20, 20, 20), wall),
                   {"wall": {"min": 1.2}, "skin": {"min": 1.2}}, max_mm=3.0)
    # four sides are walls, top and bottom are skins (floor and roof)
    assert r.min_mm["wall"] == pytest.approx(wall, abs=1e-6)
    assert r.min_mm["skin"] == pytest.approx(wall, abs=1e-6)
    if wall < 1.2:
        side = 4 * (20 * 20 + 18 * 18)          # outer + inner face area of the four sides
        assert r.thin_area_mm2["wall"]["min"] > 0.8 * side


def test_tube_wall_and_the_bore_is_not_a_wall():
    r = check_wall(shapes.tube(r_out=10.0, wall=1.5, height=20.0, segments=128), max_mm=3.0)
    # chord sag of a 128-gon: the faceted wall is a hair thinner than the round one
    assert r.min_wall_mm == pytest.approx(1.5, abs=0.01)
    # a Ø1.6 bore in a 2.2 mm wall: across the bore would read 1.6, the wall reads 2.2
    r = check_wall(shapes.tube(r_out=3.0, wall=2.2, height=10.0, segments=64),
                   max_mm=3.0, resolution=0.5)
    assert r.min_wall_mm == pytest.approx(2.2, abs=0.02)


def test_solid_block_has_no_thin_wall():
    r = check_wall(shapes.box((10, 10, 10)), max_mm=3.0)
    assert all(v is None for v in r.min_mm.values())


def test_solid_block_wider_than_search_is_reported_thick():
    r = check_wall(shapes.box((40, 40, 2.0)), max_mm=3.0)
    assert r.min_mm["skin"] == pytest.approx(2.0) and r.min_mm["wall"] is None


def test_corner_of_material_is_not_a_wall():
    # a 45° wedge: its two faces meet at a sharp edge at 45°, more than 30° from opposite
    r = check_wall(_leaning_prism(45.0), max_mm=3.0)
    assert all(v is None for v in r.min_mm.values())


def test_knife_edge_is_an_edge_not_a_wall():
    # a 10 mm tall fin tapering from 2 mm to 0.1 mm: its faces converge at ~11°, so they
    # count as facing; the tip reads thin, but within one line of a sharp edge it is "edge"
    fin = shapes.extrude([(0, 0), (2.0, 0), (1.05, 10.0), (0.95, 10.0)], 20.0)
    r = check_wall(fin, {"wall": {"min": 1.2}}, max_mm=3.0, resolution=0.25, edge_pad=0.45)
    assert r.min_mm["edge"] is not None and r.min_mm["edge"] < 0.2
    # away from the tip the fin is a real thin wall: thin, but not the 0.1 of the tip
    assert r.min_mm["wall"] is not None and 0.1 < r.min_mm["wall"] < 1.2


def test_pot_wall():
    r = check_wall(shapes.pot(wall=1.6), max_mm=4.0)
    assert 1.4 < r.min_wall_mm <= 1.62


def test_refine_keeps_area_and_winding():
    t = shapes.box((30, 2, 1)).tris
    f = refine(t, 0.7)
    e = np.linalg.norm(np.roll(f, -1, axis=1) - f, axis=2)
    assert e.max() <= 0.7 + 1e-9
    assert Mesh(f).areas.sum() == pytest.approx(Mesh(t).areas.sum())
    assert check_manifold(Mesh(t)).volume_mm3 == pytest.approx(
        np.einsum("ij,ij->i", f[:, 0], np.cross(f[:, 1], f[:, 2])).sum() / 6.0)


@pytest.mark.parametrize("tri", [
    [(0, 0, 0), (0.1, 0, 0), (0, 0, 40)],            # needle: a strip of a round wall
    [(0, 0, 0), (40, 0, 0), (20, 0.1, 0)],           # flat: two needles end to end
    [(0, 0, 0), (40, 0, 0), (39.8, 0.1, 0)],         # flat, with one short edge
    [(0, 0, 0), (40, 0, 0), (13, 25, 0)],            # nothing special
])
@pytest.mark.parametrize("first", [0, 1, 2])
def test_refine_cuts_narrow_triangles_into_few_pieces(tri, first):
    t = np.roll(np.array([tri], float), first, axis=1)
    f = refine(t, 1.0)
    cross = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
    whole = np.cross(t[0, 1] - t[0, 0], t[0, 2] - t[0, 0])
    assert np.linalg.norm(np.roll(f, -1, axis=1) - f, axis=2).max() <= 1.0 + 1e-9
    assert (cross @ whole > 0).all()                                  # winding
    assert cross.sum(axis=0) == pytest.approx(whole)                  # area
    # halving alone made 729 pieces of the needle
    assert len(f) <= 200 + 8 * np.linalg.norm(whole) / 2


def test_high_round_wall_stays_cheap_and_exact():
    r = check_wall(shapes.tube(r_out=11.0, wall=1.5, height=40.0, segments=360))
    assert r.samples < 200_000                                        # was over a million
    assert r.min_wall_mm == pytest.approx(1.5, abs=0.01)


def test_closest_points_regions():
    a, b, c = np.array([[0, 0, 0.]]), np.array([[1, 0, 0.]]), np.array([[0, 1, 0.]])
    cases = {(0.2, 0.2, 5): (0.2, 0.2, 0), (-1, -1, 0): (0, 0, 0), (2, -1, 0): (1, 0, 0),
             (-1, 2, 0): (0, 1, 0), (0.5, -1, 0): (0.5, 0, 0), (-1, 0.5, 0): (0, 0.5, 0),
             (1, 1, 0): (0.5, 0.5, 0)}
    for p, q in cases.items():
        got = closest_points(np.array([p], float), a, b, c)[0]
        assert got == pytest.approx(q), (p, got)


# --- whole run and IO ------------------------------------------------------------------

def test_lint_thin_box_fails_and_tube_passes(tmp_path):
    prof = profiles.load("p1s-petg")
    bad = lint(shapes.hollow_box((20, 20, 20), 0.8), prof, uses="watertight")
    # 0.8 mm: 1 line where watertight needs 3 (an error), 4 layers where it needs 5 (a warning)
    sev = {f.check: f.severity for f in bad.findings}
    assert not bad.ok and sev["wall"] == "error" and sev["skin"] == "warning"
    assert lint(shapes.hollow_box((20, 20, 20), 0.8), prof).ok      # decor: 2 lines, 3 layers
    good = lint(shapes.tube(r_out=10, wall=2.0), prof, uses="watertight,load")
    assert good.ok, good.findings


def test_stl_roundtrip(tmp_path):
    m = shapes.pot()
    p = tmp_path / "pot.stl"
    write_stl(m, p)
    back = read_stl(p)
    assert len(back) == len(m) and check_manifold(back).watertight


def test_ascii_stl(tmp_path):
    p = tmp_path / "a.stl"
    t = shapes.box().tris
    lines = ["solid x"]
    for tri in t:
        lines += ["facet normal 0 0 0", "outer loop"] + [f"vertex {x} {y} {z}" for x, y, z in tri]
        lines += ["endloop", "endfacet"]
    p.write_text("\n".join(lines + ["endsolid x"]))
    assert check_manifold(read_stl(p)).watertight


def test_profiles_load():
    assert "p1s-petg" in profiles.available()
    p = profiles.load("p1s-petg")
    assert p.build_volume_mm == (256.0, 256.0, 256.0) and p.default_use == "decor"
    w = p.limits("watertight")
    assert (w.wall_lines, w.floor_layers) == (3, 5)
    assert w.recommended_wall_mm == pytest.approx(1.32) and w.min_wall_mm == pytest.approx(1.188)
    assert w.recommended_skin_mm == pytest.approx(1.0) and w.min_skin_mm == pytest.approx(0.8)
    with pytest.raises(ValueError):
        profiles.load("no-such-printer")


def test_shallow_wedge_is_an_edge_however_far_it_runs():
    # a 23° wedge, like a chamfer meeting the bed or a knife-edged lip: thin for ~3 mm from
    # its tip, but a taper, not a wall (a slicer prints it down to one line)
    wedge = shapes.extrude([(0, 0), (10.0, 0), (0, 10.0 * math.tan(math.radians(23.0)))], 20.0)
    r = check_wall(wedge, {"wall": {"min": 1.2}, "skin": {"min": 0.6}}, max_mm=3.0,
                   resolution=0.25)
    assert r.min_mm["wall"] is None and r.min_mm["skin"] is None
    assert r.min_mm["edge"] is not None and r.min_mm["edge"] < 0.3


# --- spot kinds and hints ----------------------------------------------------------------

def _only_spot(mesh):
    spots = check_overhang(mesh, 45.0, bridge_max_mm=58.0, resolution=0.5).islands
    assert len(spots) == 1, spots
    return spots[0]


def test_holed_block_is_watertight():
    assert check_manifold(shapes.holed_block(30, 12, 15, 48)).watertight
    with pytest.raises(ValueError):
        shapes.holed_block(segments=30)


@pytest.mark.parametrize("d, severity", [(6.0, "info"), (12.0, "warning")])
def test_round_hole_lying_flat_is_told_by_its_size(d, severity):
    spot = _only_spot(shapes.holed_block(30, d, 15, 48))
    assert spot.kind == "hole"
    assert spot.diameter_mm == pytest.approx(d, abs=0.1)
    sev, hint = spot_hint(spot, profiles.load("p1s-petg"))
    assert sev == severity and "teardrop" in hint


def test_rounded_bottom_edge_is_a_foot():
    spot = _only_spot(shapes.rounded_foot(20, 6, 15, 16))
    assert spot.kind == "foot"
    assert spot.diameter_mm / 2 == pytest.approx(6.0, abs=0.1)
    sev, hint = spot_hint(spot, profiles.load("p1s-petg"))
    assert sev == "warning" and "chamfer" in hint


def test_ledge_shorter_than_two_lines_prints_as_is():
    prof = profiles.load("p1s-petg")
    short = _only_spot(shapes.ledge(reach=0.6, depth=10, height=10))
    assert short.kind == "ledge" and spot_hint(short, prof)[0] == "info"
    wide = _only_spot(shapes.ledge(reach=15, depth=10, height=10))
    assert wide.kind == "ledge" and spot_hint(wide, prof)[0] == "warning"


def test_wall_samples_know_their_triangle():
    m = shapes.pot(wall=0.9, lip=4.0)
    w = check_wall(m, max_mm=3.0, resolution=2.0)
    assert len(w.sample_parent) == len(w.sample_tris)
    got = np.bincount(w.sample_parent, Mesh(w.sample_tris).areas, minlength=len(m))
    assert got == pytest.approx(m.areas, abs=1e-6)


# --- the report card ---------------------------------------------------------------------

def test_card_lists_only_what_to_fix(tmp_path):
    pytest.importorskip("matplotlib")
    from will_it_print.plot import card, problems
    prof = profiles.load("p1s-petg")
    thin = shapes.pot(wall=0.9, lip=4.0)
    r = lint(thin, prof, uses="watertight", resolution=1.5)
    rows = problems(thin, r)
    assert [(p.severity, p.title) for p in rows] == [("error", "Wall too thin"),
                                                     ("warning", "Overhang too steep")]
    assert all(p.points is not None and len(p.points) for p in rows)
    card(thin, r, str(tmp_path / "card.png"), title="thin.stl")
    assert (tmp_path / "card.png").stat().st_size > 10_000
    sound = shapes.tube(r_out=10, wall=2.0)
    assert problems(sound, lint(sound, prof)) == []


def test_card_has_a_row_for_a_long_bridge_and_a_broken_mesh():
    from will_it_print.plot import problems
    prof = profiles.load("p1s-petg")
    long = shapes.bridge_block(span=70, depth=15, height=12)
    rows = problems(long, lint(long, prof, resolution=1.0))
    assert ("warning", "Bridge too long", "70 mm") in {(p.severity, p.title, p.measured)
                                                       for p in rows}
    holed = Mesh(shapes.box().tris[1:])
    rows = problems(holed, lint(holed, prof, wall=False))
    assert any(p.title == "Mesh not clean" and p.points is None for p in rows)


def test_card_shows_where_and_how_much_too_little_is_on_the_bed():
    from will_it_print.plot import problems
    prof = profiles.load("p1s-petg")
    bar = shapes.box((4.0, 4.0, 20.0))
    row, = [p for p in problems(bar, lint(bar, prof)) if p.title == "Bed contact"]
    assert (row.severity, row.measured, row.limit) == ("warning", "16.0 mm²", "min 25 mm²")
    assert row.points[:, 2] == pytest.approx(bar.bounds[0][2])
    tip = Mesh(np.array([[0, 0, 0], [10, 0, 10], [0, 10, 10]], float)[None])
    row, = [p for p in problems(tip, lint(tip, prof, wall=False)) if p.title == "Bed contact"]
    assert (row.severity, row.measured) == ("error", "none")
    assert row.points.tolist() == [[0, 0, 0]]


def test_card_text_that_is_cut_says_so():
    from will_it_print.plot import _wrap
    assert _wrap("a brim, or turn the part", 25) == ["a brim, or turn the part"]
    cut = _wrap("word " * 40, 25)
    assert len(cut) == 3 and cut[-1].endswith("…") and max(map(len, cut)) <= 25


def test_cli_counts_errors_and_warnings_in_the_last_line(tmp_path, capsys):
    from will_it_print.cli import main
    for name, mesh, code, last in (
            ("sound", shapes.tube(r_out=10, wall=2.0), 0, "=> OK"),
            ("bar", shapes.box((4.0, 4.0, 20.0)), 0, "=> OK, 1 warning")):
        write_stl(mesh, tmp_path / f"{name}.stl")
        assert main([str(tmp_path / f"{name}.stl"), "--profile", "p1s-petg"]) == code
        assert capsys.readouterr().out.splitlines()[-1].strip() == last


# --- another side ------------------------------------------------------------------------

def test_turn_keeps_the_shape_and_sets_it_on_the_bed():
    from will_it_print.orient import POSES, turn
    m = shapes.ledge(reach=15, depth=15, height=12)
    vol = check_manifold(m).volume_mm3
    for rot in POSES.values():
        t = turn(m, rot)
        assert check_manifold(t).volume_mm3 == pytest.approx(vol)
        assert t.bounds[0][2] == pytest.approx(0.0)


@pytest.mark.parametrize("part, side", [
    (lambda: shapes.bridge_block(span=70, depth=15, height=12), "upside down"),
    (lambda: shapes.holed_block(30, 12, 15, 48), "on its -Y side"),
    (lambda: shapes.rounded_foot(20, 6, 15, 16), "on its -Y side"),
])
def test_a_side_without_overhang_is_suggested(part, side):
    r = lint(part(), profiles.load("p1s-petg"), wall=False)
    assert r.pose is not None and r.pose["side"] == side and r.pose["to_fix_mm2"] == 0
    assert any(f.check == "turn" and side in f.message for f in r.findings)


def test_no_side_is_suggested_when_none_is_better():
    prof = profiles.load("p1s-petg")
    assert lint(shapes.box(), prof, wall=False).pose is None             # nothing to fix
    pot = shapes.pot(wall=0.9, lip=4.0)          # upside down its floor is a 76 mm bridge
    assert lint(pot, prof, wall=False).pose is None
    assert lint(shapes.holed_block(30, 12, 15, 48), prof, wall=False, turn=False).pose is None


# --- 3MF ---------------------------------------------------------------------------------

def _tf(rot, move=(0.0, 0.0, 0.0)) -> str:
    """A 3MF transform string for column-vector rotation ``rot`` and translation ``move``."""
    m = np.vstack([np.asarray(rot, float).T, move])
    return " ".join(f"{x:g}" for x in m.ravel())


def _bambu_like(path, *, mirror=False):
    """A 3MF laid out the way Bambu Studio saves one: the root holds a component object,
    the meshes live in 3D/Objects/, in microns; one part is a modifier."""
    import zipfile

    from will_it_print.mesh import weld
    from will_it_print.threemf import CONTENT_TYPES, CORE, PROD, rels

    def mesh_object(oid, mesh):
        v, f = weld(mesh)
        vx = "".join(f'<vertex x="{x * 1000:g}" y="{y * 1000:g}" z="{z * 1000:g}"/>'
                     for x, y, z in v)
        tx = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
        return (f'<object id="{oid}" type="model"><mesh><vertices>{vx}</vertices>'
                f"<triangles>{tx}</triangles></mesh></object>")

    objects = (f'<model unit="micron" xmlns="{CORE}"><resources>'
               + mesh_object(1, shapes.ledge(reach=15, depth=15, height=12))
               + mesh_object(3, shapes.box((5, 5, 5)))
               + "</resources></model>")
    turn_x = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]          # lay the ledge on its -Y side
    item = np.diag([-1.0, 1, 1]) if mirror else np.eye(3)
    root = (f'<model unit="millimeter" xmlns="{CORE}" xmlns:p="{PROD}"><resources>'
            f'<object id="2" type="model"><components>'
            f'<component p:path="/3D/Objects/object_1.model" objectid="1" '
            f'transform="{_tf(turn_x, (0, 0, 15))}"/>'
            f'<component p:path="/3D/Objects/object_1.model" objectid="3" '
            f'transform="{_tf(np.eye(3))}"/>'
            f'</components></object></resources>'
            f'<build><item objectid="2" transform="{_tf(item, (128, 128, 0))}"/></build>'
            f"</model>")
    config = ('<config><object id="2"><metadata key="name" value="Ledge"/>'
              '<part id="1" subtype="normal_part"/><part id="3" subtype="modifier_part"/>'
              "</object></config>")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", rels("/3D/3dmodel.model"))
        z.writestr("3D/3dmodel.model", root)
        z.writestr("3D/Objects/object_1.model", objects)
        z.writestr("Metadata/model_settings.config", config)


def test_3mf_roundtrip_keeps_every_part(tmp_path):
    from will_it_print import read_3mf, write_3mf
    parts = [("pot", shapes.pot()), ("tube", shapes.tube())]
    write_3mf(parts, tmp_path / "plate.3mf")
    back = read_3mf(tmp_path / "plate.3mf")
    assert [n for n, _ in back] == ["pot", "tube"]
    for (_, a), (_, b) in zip(parts, back):
        assert len(b) == len(a) and check_manifold(b).watertight
        assert check_manifold(b).volume_mm3 == pytest.approx(check_manifold(a).volume_mm3,
                                                             rel=1e-5)


@pytest.mark.parametrize("mirror", [False, True])
def test_bambu_3mf_is_read_as_placed_without_its_modifier(tmp_path, mirror):
    from will_it_print import read_parts
    _bambu_like(tmp_path / "b.3mf", mirror=mirror)
    [(name, m)] = read_parts(tmp_path / "b.3mf")
    ledge = shapes.ledge(reach=15, depth=15, height=12)
    assert name == "Ledge"
    man = check_manifold(m)
    assert man.watertight and man.shells == 1               # the modifier box is left out
    assert man.volume_mm3 == pytest.approx(check_manifold(ledge).volume_mm3, rel=1e-5)
    # microns came in as mm, and the part lies on its side: 15 deep in Z now
    assert (m.bounds[1] - m.bounds[0])[2] == pytest.approx(15.0, abs=1e-4)
    # lying on its side the L shape has nothing hanging out
    r = lint(m, profiles.load("p1s-petg"), wall=False)
    assert r.ok and not [f for f in r.findings if f.check == "overhang"]


def test_3mf_units_and_bad_files(tmp_path):
    import zipfile

    from will_it_print import read_3mf
    from will_it_print.threemf import CONTENT_TYPES, CORE, rels
    model = (f'<model unit="inch" xmlns="{CORE}"><resources><object id="1"><mesh><vertices>'
             '<vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/>'
             '<vertex x="0" y="0" z="1"/></vertices><triangles><triangle v1="0" v2="2" v3="1"/>'
             '<triangle v1="0" v2="1" v3="3"/><triangle v1="0" v2="3" v3="2"/>'
             '<triangle v1="1" v2="2" v3="3"/></triangles></mesh></object></resources>'
             '<build><item objectid="1"/><item objectid="1" printable="0"/></build></model>')
    with zipfile.ZipFile(tmp_path / "inch.3mf", "w") as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", rels("/3D/3dmodel.model"))
        z.writestr("3D/3dmodel.model", model)
    [(_, m)] = read_3mf(tmp_path / "inch.3mf")
    assert m.bounds[1] == pytest.approx([25.4, 25.4, 25.4])
    assert check_manifold(m).volume_mm3 == pytest.approx(25.4 ** 3 / 6)
    with zipfile.ZipFile(tmp_path / "empty.3mf", "w") as z:
        z.writestr("readme.txt", "nothing here")
    with pytest.raises(ValueError):
        read_3mf(tmp_path / "empty.3mf")


def test_cli_checks_a_3mf_part_by_part(tmp_path, capsys):
    from will_it_print import write_3mf
    from will_it_print.cli import main
    write_3mf([("good", shapes.tube(r_out=10, wall=2.0)),
               ("thin", shapes.hollow_box((20, 20, 20), 0.8))], tmp_path / "plate.3mf")
    code = main([str(tmp_path / "plate.3mf"), "--profile", "p1s-petg", "--no-turn",
                 "--use", "wasser"])
    text = capsys.readouterr().out
    assert code == 1 and "› good" in text and "› thin" in text
    assert main([str(tmp_path / "nothing.3mf")]) == 2


def test_a_3mf_saved_by_bambu_studio(tmp_path):
    # tests/data/bambu_plate.3mf: the thin demo pot and a ledge, oriented and arranged by
    # Bambu Studio 2.8 (the ledge turned over by its auto-orient), then stripped of
    # thumbnails and printer settings
    from pathlib import Path

    from will_it_print import read_parts
    parts = dict(read_parts(Path(__file__).parent / "data" / "bambu_plate.3mf"))
    assert set(parts) == {"demo_pot_thin.stl", "ledge.stl"}
    pot = parts["demo_pot_thin.stl"]
    prof = profiles.load("p1s-petg")
    r = lint(pot, prof, resolution=1.0)
    stl = lint(shapes.pot(wall=0.9, lip=4.0), prof, resolution=1.0)
    assert check_manifold(pot).volume_mm3 == pytest.approx(stl.manifold.volume_mm3, rel=1e-4)
    assert r.wall.min_wall_mm == pytest.approx(stl.wall.min_wall_mm, abs=0.02)
    assert [i.area_mm2 for i in r.overhang.islands] == pytest.approx(
        [i.area_mm2 for i in stl.overhang.islands], rel=0.01)
    assert lint(parts["ledge.stl"], prof, wall=False).ok


@pytest.mark.parametrize("mn, under_min, under_rec, expected", [
    (0.21, 0.1, 0.1, ("info", "min")),              # a speck: only mentioned
    (0.59, 1.0, 1.0, ("error", "min")),             # a real thin lip
    (0.21, 0.1, 3.0, ("warning", "recommended")),   # a speck in a wall that is just thin
    (1.25, 0.0, 0.2, ("info", "recommended")),
    (1.25, 0.0, 2.0, ("warning", "recommended")),
    (1.5, 0.0, 0.0, None),
])
def test_a_thin_speck_is_only_mentioned(mn, under_min, under_rec, expected):
    from types import SimpleNamespace
    wal = SimpleNamespace(min_mm={"wall": mn},
                          thin_area_mm2={"wall": {"min": under_min, "recommended": under_rec}})
    assert thin_severity(wal, "wall", 1.2, 1.32) == expected


@pytest.mark.parametrize("wall, warned", [(1.32, False), (1.30, True)])
def test_a_round_wall_drawn_at_the_limit_meets_it(wall, warned):
    # The facets of a round wall measure it a hair thin: 1.32 mm drawn reads 1.317 at 48
    # segments. Within LIMIT_TOL_MM of the 3-line limit it meets it; 0.02 mm under does not.
    from will_it_print.lint import lines_held
    p = profiles.load("p1s-petg")
    cup = shapes.revolve([(0, 0), (15, 0), (15, 25), (15 - wall, 25), (15 - wall, 1.0),
                          (0, 1.0)], 48)
    r = lint(cup, p, uses="watertight", resolution=1.0, turn=False)
    assert r.wall.min_wall_mm < wall
    assert any(f.check == "wall" for f in r.findings) is warned
    assert lines_held(r.wall.min_wall_mm, p) == 3     # squeezed lines: 1.30 still holds 3


def test_a_gentle_overhang_is_counted_not_listed():
    lean = 12 * math.tan(math.radians(50))           # a wall leaning out at 50°
    m = shapes.extrude([(0, 0), (10, 0), (10 + lean, 12), (0, 12)], 15)
    r = lint(m, profiles.load("p1s-petg"), wall=False)
    over = [f for f in r.findings if f.check == "overhang"]
    assert all(f.severity == "info" for f in over)
    assert any("no steeper than 55°" in f.message for f in over)
    steep = shapes.extrude([(0, 0), (10, 0), (28, 12), (0, 12)], 15)       # 56°
    assert any(f.severity == "warning" for f in lint(steep, profiles.load("p1s-petg"),
                                                    wall=False).findings
               if f.check == "overhang")


def test_findings_are_sorted_into_groups():
    prof = profiles.load("p1s-petg")
    r = lint(shapes.pot(wall=0.9, lip=4.0), prof, uses="watertight", resolution=0.8)
    status = {g["key"]: g["status"] for g in r.groups()}
    assert list(status) == ["closed", "walls", "floors", "details", "overhang", "plate"]
    assert status["closed"] == "ok" and status["walls"] == "error"
    assert status["overhang"] == "warning"
    assert r.to_dict()["groups"]["walls"]["status"] == "error"
    quick = {g["key"]: g["status"] for g in lint(shapes.pot(), prof, wall=False).groups()}
    assert quick["walls"] == quick["floors"] == quick["details"] == "skipped"


def test_uses_take_the_strictest_and_know_their_aliases(tmp_path):
    p = profiles.load("p1s-petg")
    both = p.limits("deko, tragen")
    assert both.uses == ("decor", "load") and (both.wall_lines, both.floor_layers) == (4, 6)
    assert p.limits(["wasser"]) == p.limits("watertight")
    with pytest.raises(ValueError):
        p.limits("bulletproof")
    old = tmp_path / "old.toml"                 # a profile file from before uses
    old.write_text("\n".join([
        'name = "old"', 'printer = "x"', 'material = "y"', "nozzle_mm = 0.4",
        "line_width_mm = 0.42", "min_wall_mm = 0.84", "recommended_wall_mm = 1.26",
        "layer_height_mm = 0.2", "min_skin_mm = 0.6", "recommended_skin_mm = 0.8",
        "max_overhang_deg = 45.0", "bridge_max_mm = 30.0", "build_volume_mm = []"]))
    lim = profiles.load(str(old)).limits()
    assert (lim.wall_lines, lim.floor_layers) == (3, 4)


def test_lines_and_layers_held():
    from will_it_print.lint import held_shares, layers_held, lines_held
    p = profiles.load("p1s-petg")                    # 0.44 mm lines, squeezed to 0.396
    assert [lines_held(t, p) for t in (0.2, 0.35, 0.8, 1.2, 1.32, 1.6)] == [0, 1, 2, 3, 3, 4]
    assert [layers_held(t, p) for t in (0.18, 0.6, 0.8, 1.0)] == [0, 3, 4, 5]
    r = lint(shapes.tube(r_out=12, wall=0.9, height=18, segments=64), p, uses="watertight")
    shares = held_shares(r.wall, "wall", 3)
    assert [n for n, _ in shares] == [0, 1, 2, 3]
    assert sum(a for _, a in shares) == pytest.approx(r.wall.area_mm2["wall"])
    assert max(shares, key=lambda s: s[1])[0] == 2         # the tube: 2 lines nearly all over


def test_a_slender_pin_is_found_and_a_pot_is_not():
    from will_it_print.slender import find_columns
    pin = Mesh(np.concatenate([shapes.box((20, 20, 10)).tris,
                               shapes.box((1.2, 1.2, 15), (9, 9, 10)).tris]))
    c = find_columns(pin)[0]
    assert c.height_mm == pytest.approx(15, abs=0.6) and c.thickness_mm == pytest.approx(1.2)
    fin = shapes.box((10, 1, 20))
    assert find_columns(fin)[0].ratio == pytest.approx(20, abs=1)
    assert find_columns(shapes.pot(wall=0.9))[0].ratio < 2          # a ring is stiff
    prof = profiles.load("p1s-petg")
    r = lint(pin, prof)
    assert [f.severity for f in r.findings if f.check == "slender"] == ["warning"]
    assert {g["key"]: g["status"] for g in r.groups()}["walls"] == "warning"


def test_a_wide_thin_plate_sags_only_under_load():
    posts = [shapes.box((2, 2, 20), (x, y, 0)).tris for x in (0, 58) for y in (0, 58)]
    table = Mesh(np.concatenate(posts + [shapes.box((60, 60, 0.6), (0, 0, 20)).tris]))
    prof = profiles.load("p1s-petg")
    assert not lint(table, prof, turn=False).plates
    r = lint(table, prof, uses="load", turn=False)
    assert r.plates and r.plates[0].span_mm == pytest.approx(67.7, abs=3)
    assert "sag" in {f.check for f in r.findings}


def test_slicer_presets_are_flattened_and_results_read(tmp_path, monkeypatch):
    import json

    from will_it_print import slicer
    data = tmp_path / "BambuStudio"
    for d, kind, name, body in (
            ("system/BBL", "machine", "base", {"printable_height": "250", "a": "1"}),
            ("system/BBL", "machine", "P1S", {"inherits": "base", "a": "2"}),
            ("user/1", "process", "mine", {"inherits": "std", "wall_loops": "4"}),
            ("system/BBL", "process", "std", {"wall_loops": "2", "top": "5"})):
        f = data / d / kind / f"{name}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"name": name, **body}))
    index = slicer._index(data)
    m = slicer.flatten(index, "machine", "P1S")
    assert m["a"] == "2" and m["printable_height"] == "250"
    assert m["inherits"] == "P1S" and m["name"] != "P1S" and m["from"] == "User"
    p = slicer.flatten(index, "process", "mine")             # a user preset: its system root
    assert p["inherits"] == "std" and p["wall_loops"] == "4" and p["top"] == "5"
    with pytest.raises(slicer.SlicerError):
        slicer.flatten(index, "filament", "none")
    run = slicer.parse_result({"return_code": 0, "sliced_plates": [{
        "total_predication": 5040.0, "filaments": [{"total_used_g": 35.5}],
        "feature_type_times": {"Outer wall": 2000.0, "Support": 120.0,
                               "Support interface": 60.0},
        "warning_message": "It seems object part.stl has floating cantilever."}]})
    assert run.ok and run.grams == 35.5 and run.minutes == 84.0 and run.support_minutes == 3.0
    res = slicer.SliceResult("m", "p", "f", run, run)
    sev = [s for s, _ in slicer.findings(res)]
    assert sev == ["info", "warning", "info"]
    failed = slicer.SliceResult("m", "p", "f", slicer.parse_result(
        {"return_code": -100, "error_string": "Failed slicing the model."}), None)
    assert slicer.findings(failed)[0][0] == "error"
    monkeypatch.setenv("WIP_BAMBU", str(tmp_path / "nothing"))
    with pytest.raises(slicer.SlicerError):
        slicer.find_bambu()


def test_slice_with_bambu_studio_when_installed():
    from will_it_print import slicer
    try:
        slicer.find_bambu()
    except slicer.SlicerError:
        pytest.skip("Bambu Studio not installed")
    prof = profiles.load("p1s-petg")
    r = lint(shapes.ledge(reach=25, depth=15, height=15), prof, wall=False, turn=False)
    r.add_slice(slicer.slice_part(shapes.ledge(reach=25, depth=15, height=15), prof.slicer))
    assert r.slice.plain.ok and r.slice.plain.grams > 0.5
    assert "cantilever" in r.slice.plain.warning
    assert r.slice.supported.support_minutes > 0
    assert {g["key"]: g["status"] for g in r.groups()}["slicer"] == "warning"
