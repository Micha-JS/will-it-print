"""Bugs fixed in 0.4.3: one test per finding of the code review, each on a shape whose right
answer is known by construction."""
from __future__ import annotations

import json
import struct
import time
import zipfile

import numpy as np
import pytest

from will_it_print import (
    check_manifold,
    find_bridges,
    lint,
    profiles,
    read_parts,
    shapes,
    write_stl,
)
from will_it_print.bodies import expose
from will_it_print.cli import main
from will_it_print.inside import winding_above
from will_it_print.mesh import Mesh
from will_it_print.slender import find_columns
from will_it_print.slicer import SlicerError
from will_it_print.threemf import CORE, rels
from will_it_print.wall import check_wall

P = profiles.load("p1s-petg")


def together(*meshes: Mesh) -> Mesh:
    return Mesh(np.concatenate([m.tris for m in meshes]))


def moved(m: Mesh, *by: float) -> Mesh:
    return Mesh(m.tris + np.array(by))


def told(r, check: str, severity: str | None = None) -> list[str]:
    return [f.message for f in r.findings
            if f.check == check and severity in (None, f.severity)]


def ring(r_in: float, r_out: float, rings: int = 24, segments: int = 128) -> Mesh:
    """A finely meshed tube 8 mm high (a solid rod for r_in = 0)."""
    zs = np.linspace(0, 8, rings + 1)
    inner = [(r_in, z) for z in zs[::-1]] if r_in else [(0.0, 8.0), (0.0, 0.0)]
    return shapes.revolve([(r_out, z) for z in zs] + inner, segments)


def components_3mf(meshes: list[Mesh], path) -> Mesh:
    """One 3MF object put together from ``meshes`` as components, read back."""
    objs = ""
    for k, m in enumerate(meshes, 1):
        vs = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in m.tris.reshape(-1, 3))
        ts = "".join(f'<triangle v1="{i}" v2="{i + 1}" v3="{i + 2}"/>'
                     for i in range(0, 3 * len(m), 3))
        objs += (f'<object id="{k}"><mesh><vertices>{vs}</vertices><triangles>{ts}</triangles>'
                 "</mesh></object>")
    comps = "".join(f'<component objectid="{k + 1}"/>' for k in range(len(meshes)))
    raw_3mf(f'{objs}<object id="99"><components>{comps}</components></object>', 99, path)
    (_, mesh), = read_parts(path)
    return mesh


def raw_3mf(objects: str, build: int, path) -> None:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("_rels/.rels", rels("/3D/3dmodel.model"))
        z.writestr("3D/3dmodel.model",
                   f'<model unit="millimeter" xmlns="{CORE}"><resources>{objects}</resources>'
                   f'<build><item objectid="{build}"/></build></model>')


# --- wrong verdicts ------------------------------------------------------------------------

def test_01_thin_sleeve_is_found_between_two_narrow_gaps():
    sleeve = ring(10, 10.6)
    alone = check_wall(sleeve, {"wall": {"min": 0.8}})
    built = check_wall(together(ring(0, 9.7), sleeve, ring(10.9, 12.9)), {"wall": {"min": 0.8}})
    assert built.min_mm["wall"] == pytest.approx(0.6, abs=0.01)
    assert built.thin_area_mm2["wall"]["min"] == pytest.approx(
        alone.thin_area_mm2["wall"]["min"], rel=0.02)
    # 3 mm slabs with a slot between them: no wall is made up from across the slot
    slabs = together(shapes.box((20, 4, 10)), shapes.box((20, 4, 10), (0, 4.2, 0)))
    assert check_wall(slabs, resolution=0.3).min_mm["wall"] is None


@pytest.mark.parametrize("part", [
    shapes.box((0.28, 0.28, 20)),
    shapes.prism([(0, 0), (20, 0), (20, 2), (10.12, 2), (10.12, 2.8), (9.88, 2.8), (9.88, 2),
                  (0, 2)], 20)], ids=["pin", "low rib"])
def test_02_what_is_thinner_than_any_line_is_no_mere_edge(part):
    r = lint(part, P, turn=False)
    assert told(r, "wall", "error")


def test_02_a_knife_edge_stays_an_edge():
    wedge = shapes.extrude([(0, 0), (10, 0), (5, 8)], 15)
    assert not told(lint(wedge, P, turn=False), "wall")


def test_03_a_body_turned_inside_out_beside_a_bigger_one():
    tube = shapes.tube(10, 1.5, 20)
    flipped = Mesh(tube.tris[:, ::-1])
    block = shapes.box((30, 30, 10))
    m = check_manifold(together(block, moved(flipped, 50, 10, 0)))
    assert m.volume_mm3 > 0 and m.inverted_shells == 1
    assert told(lint(together(block, moved(flipped, 50, 10, 0)), P, turn=False),
                "manifold", "error")
    # a void is a shell turned inward too, and right; so is a body inside that void
    void = shapes.hollow_box((20, 20, 20), 2.0)
    assert check_manifold(void).inverted_shells == 0
    assert check_manifold(together(void, shapes.box((5, 5, 5), (7, 7, 7)))).inverted_shells == 0


@pytest.mark.parametrize("top, origin", [
    ((20, 20, 5), (0, 0, 5)),       # face on face
    ((10, 10, 5), (5, 5, 4.8)),     # sunk in a little
    ((10, 10, 5), (5, 5, 3)),       # sunk in deep
    ((10, 10, 5), (-0.5, 5, 5)),    # half a millimetre over the edge
])
def test_04_components_that_meet_are_one_part(tmp_path, top, origin):
    mesh = components_3mf([shapes.box((20, 20, 5)), shapes.box(top, origin)],
                          tmp_path / "two.3mf")
    r = lint(mesh, P, turn=False)
    assert r.ok and not [f for f in r.findings if f.severity == "warning"]


def test_04_real_faults_in_components_are_still_found(tmp_path):
    base = shapes.box((20, 20, 5))
    # sticks out 8 mm beside the base: held where it meets the base, free beyond
    r = lint(components_3mf([base, shapes.box((18, 10, 5), (10, 5, 5))], tmp_path / "a.3mf"),
             P, turn=False)
    (_, spot), = [(k, i) for k, i in enumerate(r.overhang.islands) if i.area_mm2 > 2]
    assert spot.area_mm2 == pytest.approx(80, rel=0.02)
    assert spot.reach_mm == pytest.approx(8, abs=0.2)
    # a hole in one component is a hole
    holed = Mesh(shapes.box((5, 5, 5), (5, 5, 5)).tris[1:])
    assert not lint(components_3mf([base, holed], tmp_path / "b.3mf"), P, turn=False).ok
    # and a component that floats does float
    r = lint(components_3mf([base, shapes.box((5, 5, 5), (5, 5, 8))], tmp_path / "c.3mf"),
             P, turn=False)
    assert told(r, "overhang", "warning")


def test_04_splitting_keeps_the_surface_closed_and_its_area():
    m = together(shapes.box((20, 20, 5)), shapes.box((18, 10, 5), (10, 5, 4)))
    cut = expose(m)
    assert len(cut) > len(m) and cut.areas.sum() == pytest.approx(m.areas.sum())
    assert check_manifold(cut).open_edges == 0
    # inside the base: the underside over 10 x 10 mm and three strips 1 mm high;
    # inside the arm: the base's top over 10 x 10 mm and its side, 10 x 1 mm
    assert cut.areas[cut.buried].sum() == pytest.approx(240, abs=12)


def test_winding_counts_bodies_around_a_point():
    m = together(shapes.box((10, 10, 10)), shapes.box((10, 10, 10), (5, 0, 0)))
    p = np.array([[2, 5, 5], [7, 5, 5], [12, 5, 5], [17, 5, 5], [5, 5, 12], [5, 5, -1]], float)
    assert winding_above(p, m.tris).tolist() == [1, 2, 1, 0, 0, 0]


def arm_with_wedge(half: float, drop: float) -> Mesh:
    """An arm rising at 45° that prints as it is, with a wedge hanging from its end."""
    return shapes.prism([(0, 0), (20, 0), (20, 20), (70, 70), (70 + half, 70 - drop),
                         (70 + 2 * half, 70), (70 + 2 * half, 80), (0, 80)], 20)


def test_05_a_wedge_that_hangs_down_starts_in_the_air():
    r = lint(arm_with_wedge(7, 8.3), P, turn=False)
    (_, tip), = enumerate(i for i in r.overhang.islands if i.floating)
    assert tip.kind == "tip" and tip.z_mm == pytest.approx(61.7)
    assert any("starts in the air" in m for m in told(r, "overhang", "warning"))
    # standing on the bed it is fine, and the bottom of a bowl is no tip
    assert not told(lint(shapes.extrude([(3, 0), (6, 0), (9, 8), (0, 8)], 10), P, turn=False),
                    "overhang", "warning")
    bowl = shapes.revolve([(0.0, 0.0), (15.0, 0.0), (15.0, 20.0), (0.0, 5.0)])
    assert not lint(bowl, P, turn=False).overhang.islands


def nose() -> Mesh:
    """A ceiling over 50 mm between two walls 25 mm deep, with a triangle sticking out 10 mm
    in front; its underside is cut into three triangles, each mostly bridge."""
    at = dict(a=(-5, 0), b=(0, 0), c=(50, 0), d=(55, 0), e=(55, 25), f=(50, 25), g=(25, 35),
              h=(0, 25), i=(-5, 25))
    tris = []

    def flat(names, z, up):
        for tri in names:
            tris.append([(*at[k], z) for k in (tri if up else tri[::-1])])

    for loop, lo, hi in (("abcdefghi", 10, 13), ("abhi", 0, 10), ("cdef", 0, 10)):
        for u, v in zip(loop, loop[1:] + loop[0]):
            u0, v0, u1, v1 = ((*at[k], z) for z in (lo, hi) for k in (u, v))
            tris.extend([[u0, v0, v1], [u0, v1, u1]])
    posts, deck = ("abi", "bhi", "cde", "cef"), ("bcg", "cfg", "bgh")
    flat(posts, 0, False)
    flat(posts + deck, 13, True)
    flat(deck, 10, False)
    return Mesh(np.array(tris, float))


def test_06_a_nose_beside_a_bridge_is_a_spot():
    r = lint(nose(), P, turn=False)
    assert r.manifold.watertight
    (spot,) = r.overhang.islands
    assert spot.area_mm2 == pytest.approx(250, rel=0.05)
    assert spot.reach_mm == pytest.approx(10, abs=1)
    assert told(r, "overhang", "warning")
    assert len(r.overhang.island) == len(r.mesh) == len(r.overhang.angle_deg)


def test_07_small_pegs_in_the_air_matter():
    pegs = [shapes.box((1.3, 1.3, 6), (8 + 9 * i, 12, 10)) for i in range(3)]
    r = lint(together(shapes.bridge_block(40, 40, 15), *pegs), P, turn=False)
    assert sum("starts in the air" in m for m in told(r, "overhang", "warning")) == 3
    # as small, but held: still waved through
    assert not told(lint(shapes.ledge(reach=1.2, depth=1.5), P, turn=False),
                    "overhang", "warning")


def test_08_wrong_units_are_said_and_cost_nothing():
    metres = lint(Mesh(shapes.tube().tris / 1000), P)
    assert not metres.ok and "inches or metres" in told(metres, "size", "error")[0]
    t = time.time()
    microns = lint(Mesh(shapes.box((20, 20, 20)).tris * 1000), P)
    assert time.time() - t < 10 and "micrometres" in told(microns, "size", "error")[0]
    assert microns.wall is None
    assert told(lint(shapes.box((4, 4, 4)), P), "size", "warning")


# --- crashes and exit codes ----------------------------------------------------------------

@pytest.fixture
def good(tmp_path):
    write_stl(shapes.box(), tmp_path / "good.stl")
    return tmp_path / "good.stl"


def broken(kind: str, folder) -> str:
    path = folder / (f"{kind}.3mf" if kind in ("no corner", "zlib") else f"{kind}.stl")
    if kind == "no triangles":
        path.write_bytes(b" " * 80 + struct.pack("<I", 0))
    elif kind == "empty ascii":
        path.write_text("solid a\nendsolid a\n")
    elif kind == "short vertex":
        path.write_text("solid a\n" + "vertex 1 2\n" * 3 + "endsolid a\n")
    elif kind == "nan":
        t = shapes.box().tris.copy()
        t[0, 0, 0] = np.nan
        write_stl(Mesh(t), path)
    elif kind == "no corner":
        raw_3mf('<object id="1"><mesh><vertices><vertex x="0" y="0" z="0"/></vertices>'
                '<triangles><triangle v1="0" v2="0"/></triangles></mesh></object>', 1, path)
    else:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("3D/3dmodel.model", "x" * 500)
            at = z.getinfo("3D/3dmodel.model").header_offset + 30 + len("3D/3dmodel.model")
        data = bytearray(path.read_bytes())
        data[at:at + 4] = b"\xff" * 4
        path.write_bytes(data)
    return str(path)


@pytest.mark.parametrize("kind", ["no triangles", "empty ascii", "short vertex", "nan",
                                  "no corner", "zlib"])
def test_09_a_broken_file_is_exit_2_and_one_line(tmp_path, capsys, kind):
    assert main([broken(kind, tmp_path)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("will-it-print: ") and err.count("\n") == 1


def test_09_a_card_that_cannot_be_drawn_is_exit_2(good, tmp_path, capsys, monkeypatch):
    pytest.importorskip("matplotlib")
    assert main([str(good), "--png", str(tmp_path / "nowhere" / "x.png")]) == 2
    assert main([str(good), "--png", str(tmp_path / "x.foo")]) == 2
    monkeypatch.setitem(__import__("sys").modules, "matplotlib", None)
    assert main([str(good), "--png", str(tmp_path / "x.png")]) == 2
    assert "needs matplotlib" in capsys.readouterr().err


def test_10_redirected_output_in_an_old_code_page(good, monkeypatch):
    import io
    import sys
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    assert main([str(good)]) == 0
    sys.stdout.flush()
    assert "✓" in raw.getvalue().decode("utf-8")


@pytest.mark.parametrize("value", ["0", "nan", "-1", "inf", "0.001"])
def test_16_a_resolution_that_is_no_length_is_refused(good, value):
    with pytest.raises(SystemExit) as e:
        main([str(good), f"--resolution={value}"])
    assert e.value.code == 2
    with pytest.raises(ValueError):
        lint(shapes.box(), P, resolution=float(value))


def test_17_the_other_files_are_still_reported(good, tmp_path, capsys):
    bad = broken("nan", tmp_path)
    assert main([str(good), bad, str(good), "--json"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert [p["file"] for p in out] == [str(good)] * 2


# --- the rest ------------------------------------------------------------------------------

def test_11_a_closed_sheet_without_thickness_is_an_error():
    q = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]], float)
    sheet = Mesh(q[[[0, 1, 2], [0, 2, 3], [1, 0, 3], [1, 3, 2]]])
    m = check_manifold(sheet)
    assert m.watertight and m.sheet_shells == 1
    assert not lint(sheet, P).ok


@pytest.mark.parametrize("run", ["false", "not executable"])
def test_12_bambu_studio_that_does_not_run_says_nothing_about_the_part(
        good, tmp_path, monkeypatch, capsys, run):
    import sys
    for kind in ("machine", "process", "filament"):
        d = tmp_path / "data" / "system" / "BBL" / kind
        d.mkdir(parents=True)
        (d / "x.json").write_text(json.dumps({"name": P.slicer[kind]}))
    exe = tmp_path / "bambu"
    exe.write_text(f"#!{sys.executable}\nraise SystemExit(1)\n")
    exe.chmod(0o755 if run == "false" else 0o644)
    monkeypatch.setenv("WIP_BAMBU", str(exe))
    monkeypatch.setenv("WIP_BAMBU_DATA", str(tmp_path / "data"))
    from will_it_print.slicer import slice_part
    with pytest.raises(SlicerError):
        slice_part(shapes.box(), P.slicer)
    assert main([str(good), "--profile", "p1s-petg", "--slice"]) == 2
    got = capsys.readouterr()
    assert "=> OK" in got.out and "--slice" in got.err


def test_13_a_cone_is_not_slender_a_spire_on_a_foot_is():
    cone = shapes.revolve([(0.0, 0.0), (10.0, 0.0), (0.0, 40.0)])
    assert find_columns(cone)[0].ratio < 5
    spire = shapes.revolve([(0.0, 0.0), (10.0, 0.0), (1.0, 12.0), (1.0, 50.0), (0.0, 50.0)])
    worst = find_columns(spire)[0]
    assert worst.ratio == pytest.approx(38 / (2 * 0.866), rel=0.05)


def test_14_a_triangle_without_area_does_not_cut_a_bridge_off_its_wall():
    block = shapes.bridge_block()
    a, b = np.array([5.0, 0, 10]), np.array([5.0, 10, 10])
    mid, out = (a + b) / 2, []
    for t in block.tris:
        ia, ib = ((np.abs(t - c).max(axis=1) < 1e-9) for c in (a, b))
        wall = abs(np.cross(t[1] - t[0], t[2] - t[0])[2]) < 1e-9
        if ia.any() and ib.any() and wall:      # the wall meets the edge in two halves ...
            i, j = int(ia.argmax()), int(ib.argmax())
            t1, t2 = t.copy(), t.copy()
            t1[i], t2[j] = mid, mid
            out += [t1, t2, np.array([a, b, mid] if (j - i) % 3 == 1 else [b, a, mid])]
        else:                                   # ... and the ceiling in one
            out.append(t)
    mesh = Mesh(np.array(out))
    assert len(mesh) == len(block) + 2 and check_manifold(mesh).watertight
    bridge, = find_bridges(mesh).bridges
    assert bridge.span_mm == pytest.approx(20) and bridge.loose_mm2 == pytest.approx(0)


def test_15_many_pins_do_not_take_forever():
    k = 30
    plate = shapes.box((4 * k + 2, 4 * k + 2, 2)).tris
    pin = shapes.box((2, 2, 8)).tris
    at = np.stack(np.meshgrid(np.arange(k), np.arange(k)), -1).reshape(-1, 2) * 4.0 + 1
    pins = (pin[None] + np.column_stack([at, np.full(len(at), 1.9)])[:, None, None]
            ).reshape(-1, 3, 3)
    t = time.time()
    cols = find_columns(Mesh(np.concatenate([plate, pins])))
    assert time.time() - t < 5
    assert sum(c.height_mm > 7 for c in cols) == k * k


def test_18_dollar_signs_in_a_file_name(tmp_path):
    pytest.importorskip("matplotlib")
    from will_it_print.plot import card
    card(shapes.box(), lint(shapes.box(), P), str(tmp_path / "c.png"), title="a_$5_$x_{.stl")
    assert (tmp_path / "c.png").stat().st_size > 10_000


def test_19_the_card_gives_the_limit_the_wall_misses():
    from will_it_print.plot import problems
    tube = shapes.tube(10, 1.25)
    row, = problems(tube, lint(tube, P, uses="watertight"))
    assert row.measured.startswith("1.25 mm") and row.limit.startswith("min 1.32 mm")


def test_20_the_card_does_not_draw_every_sample():
    from will_it_print.plot import _coloured, problems
    cube = shapes.box((100, 100, 100))
    r = lint(cube, P)
    tris, _ = _coloured(cube, r, problems(cube, r))
    assert len(tris) < r.wall.samples / 5
    # a thin wall keeps its samples: only the thin band is coloured
    pot = shapes.pot(wall=0.9, lip=4.0)
    r = lint(pot, P, uses="watertight")
    tris, col = _coloured(pot, r, problems(pot, r))
    thin = Mesh(tris[col[:, 0] > 0.85]).areas.sum()
    assert Mesh(tris).areas.sum() == pytest.approx(pot.areas.sum())
    assert 0.3 * pot.areas.sum() < thin < 0.7 * pot.areas.sum()


def test_21_the_readme_shows_what_the_tool_prints(capsys, monkeypatch):
    from pathlib import Path
    root = Path(__file__).parent.parent
    block = (root / "README.md").read_text(encoding="utf-8").split("```console\n")[1]
    command, *want = block.split("```")[0].strip().splitlines()
    monkeypatch.chdir(root / "docs")
    main(command.split()[2:])
    assert capsys.readouterr().out.strip().splitlines() == want
