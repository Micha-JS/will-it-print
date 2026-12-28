"""Bugs fixed in 0.4.4: one test per finding of the second code review, each on a shape whose
right answer is known by construction."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest
from test_regressions_043 import P, components_3mf, moved, together, told

from will_it_print import check_manifold, lint, shapes
from will_it_print.bodies import expose
from will_it_print.inside import Above
from will_it_print.mesh import Mesh
from will_it_print.wall import check_wall

CUBE = shapes.box((20, 20, 20))


def octahedron(r: float, inward: bool = False) -> Mesh:
    x, y, z = np.eye(3) * r
    t = [[sx * x, sy * y, sz * z] if sx * sy * sz > 0 else [sx * x, sz * z, sy * y]
         for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    t = np.array(t)
    return Mesh(t[:, ::-1] if inward else t)


def sheet(a, b, c) -> Mesh:
    """Two triangles back to back."""
    return Mesh(np.array([[a, b, c], [a, c, b]], dtype=float))


def rods(n: int, deg: float) -> Mesh:
    """``n`` round rods in two layers, crossing at right angles and sunk into each other."""
    out = []
    for k in range(n):
        r = shapes.revolve([(1.5, 0), (1.5, 150), (0, 150), (0, 0)], 32).tris[..., [2, 0, 1]]
        a = np.radians(deg + 90 * (k >= n // 2))
        x, y = r[..., 0] - 75, r[..., 1] + (k % (n // 2) - (n // 2 - 1) / 2) * 8
        out.append(np.stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a),
                             r[..., 2] + 1.5 + 2.5 * (k >= n // 2)], -1))
    return Mesh(np.concatenate(out))


# --- wrong verdicts ------------------------------------------------------------------------

@pytest.mark.parametrize("crumb", [
    sheet((0, 0, 0), (1, 0, 0), (3, 0, 0)),             # corners in a line
    sheet((0, 0, 0), (0.2, 0, 0), (0, 0.2, 0)),
    octahedron(0.02, inward=True),
    octahedron(0.02),                                   # would start in the air
])
def test_01_crumbs_do_not_fail_a_good_part(crumb):
    r = lint(together(CUBE, moved(crumb, 25, 5, 5)), P, turn=False)
    assert r.ok and not told(r, "overhang", "warning")


def test_01_what_is_no_crumb_still_fails():
    for bad in (sheet((0, 0, 0), (5, 0, 0), (0, 5, 0)), octahedron(3, inward=True)):
        r = lint(together(CUBE, moved(bad, 30, 5, 5)), P, turn=False)
        assert not r.ok and r.manifold.crumb_shells == 0


@pytest.mark.parametrize("size", [20.0, 200.0])
def test_02_a_strip_that_sticks_out_is_found_on_any_size(tmp_path, size):
    r = lint(components_3mf([shapes.box((size - 1.9, size, 5)),
                             shapes.box((size, size, 5), (0, 0, 5))], tmp_path / "a.3mf"),
             P, turn=False, wall=False)
    spot, = r.overhang.islands
    assert spot.area_mm2 == pytest.approx(1.9 * size, rel=0.01)
    assert spot.reach_mm == pytest.approx(1.9, abs=0.02)


@pytest.mark.parametrize("h,radius", [(20, 15), (30, 20), (40, 30)])
def test_02_a_tip_inside_another_body_is_not_in_the_air(h, radius):
    cone = shapes.revolve([(0, 0), (radius, h), (0, h)], 64)
    r = lint(together(shapes.box((30, 30, 10), (-15, -15, 0)), moved(cone, 0, 0, 7)), P,
             turn=False, wall=False)
    assert not any(i.floating for i in r.overhang.islands)


def test_03_a_body_that_hangs_itself_holds_nothing(tmp_path):
    post, board = shapes.box((5, 20, 40)), shapes.box((25, 20, 3), (5, 0, 20))
    lip = shapes.box((0.8, 20, 3), (30, 0, 20))
    for k, parts in enumerate(([post, board, lip], [post, board])):
        r = lint(components_3mf(parts, tmp_path / f"{k}.3mf"), P, turn=False)
        spot, = r.overhang.islands
        reach = 25.8 if lip in parts else 25.0
        assert spot.area_mm2 == pytest.approx(20 * reach, rel=0.01)
        assert spot.reach_mm == pytest.approx(reach, abs=0.02) and not r.overhang.bridges
    # with a post under the far end it is a bridge
    r = lint(components_3mf([post, board, shapes.box((5, 20, 40), (30, 0, 0))],
                            tmp_path / "c.3mf"), P, turn=False)
    bridge, = r.overhang.bridges
    assert bridge.span_mm == pytest.approx(25) and not r.overhang.islands


def test_03_a_bridge_in_two_halves_is_one_bridge(tmp_path):
    halves = [shapes.box((5, 20, 20)), shapes.box((15, 20, 3), (5, 0, 17)),
              shapes.box((15, 20, 3), (20, 0, 17)), shapes.box((5, 20, 20), (35, 0, 0))]
    r = lint(components_3mf(halves, tmp_path / "a.3mf"), P, turn=False)
    bridge, = r.overhang.bridges
    assert bridge.span_mm == pytest.approx(30) and not r.overhang.islands


def test_04_small_studs_are_judged_one_by_one():
    base = shapes.box((30, 30, 5))

    def studs(height: float) -> Mesh:
        return together(base, *(shapes.box((0.25, 0.25, height), (2 + 4.5 * i, 2 + 4.5 * j, 5))
                                for i in range(6) for j in range(6)))
    r = lint(studs(0.2), P, turn=False)
    assert r.ok and not told(r, "wall")
    assert not lint(studs(2.0), P, turn=False).ok       # each is a pin of its own
    # a rib as low as the studs, but in one piece
    assert not lint(together(base, shapes.box((26, 0.25, 0.2), (2, 10, 5))), P, turn=False).ok


def test_05_only_the_run_with_support_fails(tmp_path, monkeypatch):
    for kind in ("machine", "process", "filament"):
        d = tmp_path / "data" / "system" / "BBL" / kind
        d.mkdir(parents=True)
        (d / "x.json").write_text(json.dumps({"name": P.slicer[kind]}))
    exe = tmp_path / "bambu"
    exe.write_text(f"""#!{sys.executable}
import json, sys
if "process-1" in " ".join(sys.argv):
    sys.exit(9)
plate = {{"total_predication": 3600, "filaments": [{{"total_used_g": 12.5}}]}}
out = sys.argv[sys.argv.index("--outputdir") + 1]
json.dump({{"return_code": 0, "sliced_plates": [plate]}}, open(out + "/result.json", "w"))
""")
    exe.chmod(0o755)
    monkeypatch.setenv("WIP_BAMBU", str(exe))
    monkeypatch.setenv("WIP_BAMBU_DATA", str(tmp_path / "data"))
    from will_it_print.slicer import slice_part
    res = slice_part(shapes.box(), P.slicer)
    assert res.plain.ok and res.plain.grams == 12.5
    assert not res.supported.ok and "wrote no result" in res.supported.error


# --- speed: counted, not timed, so a slow machine does not fail them -----------------------

def test_06_what_lies_flush_is_not_cut_at_all(tmp_path):
    m = components_3mf([shapes.box((200, 200, 100)), shapes.box((200, 200, 100), (0, 0, 100))],
                       tmp_path / "a.3mf")
    cut = expose(m)
    assert len(cut) == len(m) and cut.areas[cut.buried].sum() == pytest.approx(2 * 200 * 200)


def test_07_crossed_rods_stay_few_triangles():
    straight, askew = expose(rods(4, 0)), expose(rods(4, 45))
    for cut in (straight, askew):
        assert len(cut) < 8000 and check_manifold(cut).open_edges == 0
    hidden = [c.areas[c.buried].sum() for c in (straight, askew)]
    assert hidden[0] == pytest.approx(hidden[1], rel=0.02)


def test_07_a_long_needle_is_only_in_the_cells_it_passes():
    straight, askew = Above(rods(20, 0).tris), Above(rods(20, 45).tris)
    assert len(askew.tri) < 3 * len(straight.tri)
    rng = np.random.default_rng(1)
    p = rng.uniform(-60, 60, (4000, 3)) * [1, 1, 0.05] + [0, 0, 3]
    a = np.radians(45)
    turned = np.column_stack([p[:, 0] * np.cos(a) - p[:, 1] * np.sin(a),
                              p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a), p[:, 2]])
    same = straight.winding(p) == askew.winding(turned)
    assert same.mean() > 0.999 and straight.winding(p).max() == 2


def test_08_voids_are_told_from_bodies_inside_out():
    at = [(x, y, z) for x in (3, 9, 15) for y in (3, 9, 15) for z in (3, 9, 15)]
    voids = [Mesh(shapes.box((2, 2, 2), o).tris[:, ::-1]) for o in at]
    assert check_manifold(together(CUBE, *voids)).inverted_shells == 0
    assert check_manifold(together(CUBE, *voids, moved(voids[0], 30, 0, 0))
                          ).inverted_shells == 1


def test_09_only_what_is_near_the_border_is_cut():
    vase = shapes.revolve([(20, 0), (20, 60), (18, 60), (18, 2), (0, 2), (0, 0)], 720)
    cut = expose(together(vase, shapes.box((15, 6, 10), (17, -3, 25))))
    kept = {t.tobytes() for t in cut.tris}
    untouched = sum(t.tobytes() in kept for t in vase.tris)
    assert untouched > 0.9 * len(vase) and len(cut) < 2 * len(vase)


def test_10_a_wall_just_over_the_search_limit_is_not_looked_at_again(monkeypatch):
    import will_it_print.wall as w
    asked = []

    class Counting(w.cKDTree):
        def query(self, x, *args, **kw):
            asked.append(len(x))
            return super().query(x, *args, **kw)
    monkeypatch.setattr(w, "cKDTree", Counting)
    plate = Mesh(w.refine(shapes.box((40, 40, 3.2)).tris, 0.7))
    assert check_wall(plate).min_mm["wall"] is None
    assert sum(asked) < 3 * asked[0]
