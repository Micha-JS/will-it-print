"""Run every check against a profile and turn the numbers into findings."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import orient, slicer
from .bodies import expose
from .manifold import ManifoldResult, check_manifold
from .mesh import Mesh
from .orient import POSES
from .overhang import Island, OverhangResult, check_overhang
from .profiles import Limits, Profile
from .slender import Column, Plate, find_columns, find_plates
from .slicer import SliceResult
from .wall import LIMIT_TOL_MM, SPECK_MM2, WallResult, check_wall

ERROR, WARNING, INFO = "error", "warning", "info"
SHOWN_SPOTS = 5            # overhang spots listed one by one, largest first
MIN_RESOLUTION_MM = 0.05   # finer sampling than this only costs time and memory
MAX_SAMPLES = 4_000_000    # a surface that would give more is sampled more coarsely
TINY_MM, SMALL_MM = 1.0, 5.0   # a part no larger than this: an error, a warning
HUGE = 10.0                # x the build volume's longest side: not measured any further
HUGE_MM = 5000.0           # the same for a profile without a build volume


def thin_severity(wal: WallResult, kind: str, lo: float, rec: float) -> tuple[str, str] | None:
    """How a thin ``kind`` ("wall" or "skin") is judged: ``(severity, limit name)``, or
    None when nothing is under ``rec``. Under ``lo`` is an error and under ``rec`` a
    warning, but only when that much surface is thin; a speck under ``SPECK_MM2`` is info.
    Within ``LIMIT_TOL_MM`` under a limit counts as meeting it (facets of a round wall)."""
    mn = wal.min_mm[kind]
    if mn is None or mn >= rec - LIMIT_TOL_MM:
        return None
    under_lo = mn < lo - LIMIT_TOL_MM
    area = wal.thin_area_mm2[kind]
    if under_lo and area.get("min", 0.0) >= SPECK_MM2:
        return ERROR, "min"
    if area.get("recommended", 0.0) >= SPECK_MM2:
        return WARNING, "recommended"
    return INFO, "min" if under_lo else "recommended"


# The report is sorted into groups, one question each, in this order.
GROUPS: tuple[tuple[str, str], ...] = (
    ("closed", "Closed"),                   # is the surface a closed solid?
    ("walls", "Walls"),                     # enough lines side by side?
    ("floors", "Floors & roofs"),           # enough layers stacked?
    ("details", "Fine details"),            # tips and edges the slicer leaves off
    ("overhang", "Overhangs & bridges"),    # what hangs in the air
    ("plate", "Plate"),                     # does it fit, does it stick
    ("slicer", "Slicer"),                   # what the slicer itself says
)
CHECK_GROUP = {"manifold": "closed", "wall": "walls", "skin": "floors", "edge": "details",
               "overhang": "overhang", "bridge": "overhang", "turn": "overhang",
               "size": "plate", "bed": "plate", "slice": "slicer", "slender": "walls",
               "sag": "floors"}
OK, SKIPPED = "ok", "skipped"


@dataclass(frozen=True)
class Finding:
    severity: str
    check: str
    message: str

    @property
    def group(self) -> str:
        return CHECK_GROUP.get(self.check, "plate")


@dataclass
class Report:
    profile: Profile
    size_mm: list[float]
    manifold: ManifoldResult
    overhang: OverhangResult
    wall: WallResult | None
    findings: list[Finding] = field(default_factory=list)
    pose: dict | None = None     # a side it prints better on, when there is one
    limits: Limits | None = None  # the wall and floor limits for the part's uses
    columns: list[Column] = field(default_factory=list)   # most slender first
    plates: list[Plate] = field(default_factory=list)     # (only looked for under load)
    slice: SliceResult | None = None                      # from --slice
    mesh: Mesh | None = field(default=None, repr=False)
    # what the overhang and wall arrays are about: the input, some triangles split

    @property
    def ok(self) -> bool:
        return not any(f.severity == ERROR for f in self.findings)

    def groups(self) -> list[dict]:
        """One entry per group of ``GROUPS``: ``key``, ``title``, ``status`` (error,
        warning, ok, or skipped when its check did not run) and its findings. The slicer
        group is left out when the part was not sliced."""
        out = []
        for key, title in GROUPS:
            mine = [f for f in self.findings if f.group == key]
            if key == "slicer" and not mine:
                continue
            if key in ("walls", "floors", "details") and self.wall is None:
                status = SKIPPED
            elif any(f.severity == ERROR for f in mine):
                status = ERROR
            elif any(f.severity == WARNING for f in mine):
                status = WARNING
            else:
                status = OK
            out.append({"key": key, "title": title, "status": status, "findings": mine})
        return out

    def to_dict(self) -> dict:
        return {"ok": self.ok, "profile": self.profile.name, "size_mm": self.size_mm,
                "groups": {g["key"]: {"status": g["status"],
                                      "findings": [f.__dict__ for f in g["findings"]]}
                           for g in self.groups()},
                "findings": [f.__dict__ for f in self.findings],
                "manifold": self.manifold.to_dict(), "overhang": self.overhang.to_dict(),
                "wall": self.wall.to_dict() if self.wall else None, "pose": self.pose,
                "limits": self.limits.__dict__ if self.limits else None,
                "columns": [c.to_dict() for c in self.columns],
                "plates": [p.to_dict() for p in self.plates],
                "slice": self.slice.to_dict() if self.slice else None}

    def add_slice(self, res: SliceResult) -> None:
        """Put a Bambu Studio slice into the report (the slicer group)."""
        self.slice = res
        for sev, msg in slicer.findings(res):
            self.findings.append(Finding(sev, "slice", msg))


def lint(mesh: Mesh, profile: Profile, *, uses: str | list[str] | None = None,
         wall: bool = True, turn: bool = True, resolution: float = 1.0) -> Report:
    """Every check of ``mesh`` against ``profile``. ``uses``: what the part is for
    ("decor", "watertight", "load", or several; default the profile's), which sets the
    wall lines and floor layers it needs. ``turn`` also tries the part on its other sides
    when its overhangs need fixing (a few more overhang checks). ValueError for a mesh
    without triangles or a ``resolution`` that is no length."""
    if not len(mesh) or not np.isfinite(mesh.tris).all():
        raise ValueError("nothing to check: no triangles, or a coordinate is not a number")
    if not math.isfinite(resolution) or resolution < MIN_RESOLUTION_MM:
        raise ValueError(f"resolution must be at least {MIN_RESOLUTION_MM:g} mm")
    lims = profile.limits(uses)
    lo, hi = mesh.bounds
    size = [float(x) for x in hi - lo]
    man = check_manifold(mesh)
    # Far too big for the printer is a wrong unit or the wrong file: say so, and don't
    # measure square metres of it at 1 mm.
    huge = max(size) > (HUGE * max(profile.build_volume_mm) if profile.build_volume_mm
                        else HUGE_MM)
    asked = resolution
    resolution = max(resolution, math.sqrt(float(mesh.areas.sum()) / (0.35 * MAX_SAMPLES)))
    if huge:
        wall = turn = False
        resolution = max(resolution, max(size) / 200.0)
    if not man.open_edges and not man.flipped_edges:     # else inside and outside are guesses
        mesh = expose(mesh, resolution)
    ovh = check_overhang(mesh, profile.max_overhang_deg, bridge_max_mm=profile.bridge_max_mm,
                         resolution=resolution)
    mesh = ovh.mesh
    wal = None
    if wall:
        lw, h = profile.line_width_mm * profile.line_squeeze, profile.layer_height_mm
        wal = check_wall(mesh, {"wall": {"min": lims.min_wall_mm,
                                         "recommended": lims.recommended_wall_mm,
                                         **{f"lines_{k}": profile.min_line_mm if k == 1
                                            else k * lw for k in range(1, lims.wall_lines + 1)}},
                                "skin": {"min": lims.min_skin_mm,
                                         "recommended": lims.recommended_skin_mm,
                                         **{f"layers_{k}": k * h - 1e-6
                                            for k in range(1, lims.floor_layers + 1)}},
                                "edge": {"line": profile.line_width_mm}},
                         max_mm=max(3.0, 2.0 * lims.recommended_wall_mm),
                         resolution=resolution, edge_pad=profile.line_width_mm,
                         min_line=profile.min_line_mm)
    r = Report(profile=profile, size_mm=size, manifold=man, overhang=ovh, wall=wal,
               limits=lims, mesh=mesh)
    if wal is not None:
        r.columns = [c for c in find_columns(mesh, min_thickness=profile.min_line_mm)
                     if c.ratio > profile.slender_ratio]
        if "load" in lims.uses:
            r.plates = [p for p in find_plates(wal.sample_tris, wal.thickness, wal.kind,
                                               float(lo[2]), resolution=resolution)
                        if p.ratio > profile.sag_ratio]
    add = r.findings.append

    # --- watertightness
    if man.open_edges:
        add(Finding(ERROR, "manifold", f"{man.open_edges} open edge(s): the surface has holes"))
    if man.overshared_edges:
        add(Finding(ERROR, "manifold", f"{man.overshared_edges} edge(s) shared by three or "
                    "more triangles: an internal wall or touching bodies"))
    if man.flipped_edges:
        add(Finding(ERROR, "manifold", f"{man.flipped_edges} edge(s) with inconsistent "
                    "winding: some triangles face the wrong way"))
    if man.volume_mm3 < 0:
        add(Finding(ERROR, "manifold", "negative volume: the mesh is inside out"))
    elif man.inverted_shells:
        add(Finding(ERROR, "manifold", f"{man.inverted_shells} shell(s) inside out: a body "
                    "whose triangles all face inward"))
    if man.sheet_shells:
        add(Finding(ERROR, "manifold", f"{man.sheet_shells} shell(s) without thickness: "
                    "sheets, nothing to print"))
    if man.crumb_shells:
        add(Finding(INFO, "manifold", f"{man.crumb_shells} crumb(s) under {SPECK_MM2:g} mm², "
                    "flat or inside out: the slicer leaves them off"))
    if man.degenerate:
        add(Finding(WARNING, "manifold", f"{man.degenerate} degenerate (zero-area) triangle(s)"))
    if man.shells > (1 if mesh.bodies is None else len(np.unique(mesh.bodies))):
        add(Finding(WARNING, "manifold", f"{man.shells} separate shells: several bodies, "
                    "or an enclosed void"))

    # --- a size that says the units are wrong
    units = "an STL has no units, mm are assumed: was it saved in {}?"
    if max(size) < SMALL_MM:
        add(Finding(ERROR if max(size) < TINY_MM else WARNING, "size",
                    f"only {max(size):.3g} mm large: " + units.format("inches or metres")))
    elif huge:
        add(Finding(ERROR, "size", f"{max(size):.0f} mm large, not measured further: "
                    + units.format("micrometres")))
    if resolution > asked and not huge:
        add(Finding(INFO, "size", f"a very large surface: measured every {resolution:.1f} mm "
                    f"instead of every {asked:g} mm"))

    # --- build volume
    if profile.build_volume_mm:
        fits = all(s <= b for s, b in zip(sorted(size), sorted(profile.build_volume_mm)))
        as_is = all(s <= b for s, b in zip(size, profile.build_volume_mm))
        if not fits:
            add(Finding(ERROR, "size", f"{_fmt3(size)} mm does not fit the build volume "
                        f"{_fmt3(profile.build_volume_mm)} mm in any axis-aligned pose"))
        elif not as_is:
            add(Finding(WARNING, "size", "does not fit as oriented; it fits when turned"))

    # --- first layer
    if ovh.bed_area_mm2 <= 0:
        add(Finding(ERROR, "bed", "nothing lies flat on the bed: the part needs a flat "
                    "bottom face, or a different orientation"))
    elif ovh.bed_area_mm2 < MIN_BED_MM2:
        add(Finding(WARNING, "bed", f"only {ovh.bed_area_mm2:.1f} mm² on the bed: poor "
                    "adhesion, consider a brim or another orientation"))

    # --- overhangs, spot by spot (bridges are already out)
    lim_deg, small = profile.max_overhang_deg, profile.min_overhang_mm2
    fix, fine = to_fix_spots(ovh, profile)
    judged = {k for k, _ in fix + fine}
    tiny = [i for k, i in enumerate(ovh.islands) if k not in judged]
    for k, i in fix[:SHOWN_SPOTS]:
        sev, hint = spot_hint(i, profile)
        if i.kind == "tip":
            add(Finding(sev, "overhang", f"spot {k + 1}: at ({_fmt3(i.at_mm)}), "
                        f"{i.z_mm:.1f} mm above the bed: {hint}"))
            continue
        add(Finding(sev, "overhang", f"spot {k + 1}: {i.area_mm2:.0f} mm² steeper than "
                    f"{lim_deg:g}° at ({_fmt3(i.at_mm)}), steepest {i.steepest_deg:.0f}°: "
                    f"{hint}"))
    if len(fix) > SHOWN_SPOTS:
        rest = fix[SHOWN_SPOTS:]
        add(Finding(WARNING, "overhang", f"... and {len(rest)} more spot(s) to fix, "
                    f"{sum(i.area_mm2 for _, i in rest):.0f} mm²"))
    # the spots that print as they are: one line per reason, however many there are
    groups: dict[str, list[Island]] = {}
    for _, i in fine:
        groups.setdefault(_fine_reason(i, profile), []).append(i)
    for reason, spots in groups.items():
        n, area = len(spots), sum(i.area_mm2 for i in spots)
        if reason == "gentle":
            text = (f"{n} spot(s) no steeper than {lim_deg + GENTLE_DEG:g}° ({area:.0f} mm²):"
                    " they print, a little rougher underneath")
        elif reason == "short":
            text = (f"{n} spot(s) sticking out no more than "
                    f"{SHORT_LINES * profile.line_width_mm:.1f} mm ({area:.0f} mm²): they "
                    "print as they are")
        else:
            text = (f"{n} round hole(s) lying flat, up to Ø{SMALL_HOLE_MM:g} mm ({area:.0f} "
                    "mm² at their tops): they print as they are; a teardrop top makes them "
                    "clean")
        add(Finding(INFO, "overhang", text))
    if tiny:
        add(Finding(INFO, "overhang", f"{len(tiny)} spot(s) under {small:g} mm² "
                    f"({sum(i.area_mm2 for i in tiny):.1f} mm² in all): too small to matter"))

    # --- bridges (their area is already out of the overhang above)
    lim = profile.bridge_max_mm
    long = ovh.long_bridges
    for b in long[:3]:
        add(Finding(WARNING, "bridge", f"bridge {b.span_mm:.0f} mm long at ({_fmt3(b.at_mm)}),"
                    f" over {lim:g} mm: it will sag; add a pillar or an arch, or shorten it"))
    if len(long) > 3:
        add(Finding(WARNING, "bridge", f"... and {len(long) - 3} more bridge(s) over {lim:g} mm"))
    fine = [b for b in ovh.bridges if b.span_mm <= lim]
    if fine:
        add(Finding(INFO, "bridge", f"{len(fine)} bridge(s), longest {fine[0].span_mm:.0f} mm,"
                    f" within {lim:g} mm ({sum(b.area_mm2 for b in fine):.0f} mm²): printed "
                    "without support, not counted as overhang"))

    # --- another side to print it on
    if turn:
        r.pose = suggest_pose(mesh, profile, to_fix_mm2(ovh, profile), resolution=resolution)
        if r.pose:
            add(Finding(INFO, "turn", pose_text(r.pose)))

    # --- walls (line widths), skins (layers), edges (information only)
    if wal is not None:
        for kind, lo, rec, what, need in (
                ("wall", lims.min_wall_mm, lims.recommended_wall_mm, "wall",
                 f"{lims.label} needs {lims.wall_lines} lines"),
                ("skin", lims.min_skin_mm, lims.recommended_skin_mm, "floor / roof / ledge",
                 f"{lims.label} needs {lims.floor_layers} layers")):
            judged = thin_severity(wal, kind, lo, rec)
            if judged is None:
                continue
            sev, limit = judged
            mn = wal.min_mm[kind]
            held = (lines_held(mn, profile) if kind == "wall" else layers_held(mn, profile))
            unit = "line" if kind == "wall" else "layer"
            where = f" at ({_fmt3(wal.at_mm[kind])})"
            if sev == ERROR:
                add(Finding(ERROR, kind, f"thinnest {what} {mn:.2f} mm = {held} {unit}(s)"
                            f"{where}; {need} (under {lo:.2f} mm fails): "
                            f"{wal.thin_area_mm2[kind]['min']:.1f} mm² of surface is that thin"))
            elif sev == WARNING:
                add(Finding(WARNING, kind, f"thinnest {what} {mn:.2f} mm{where}, under the "
                            f"{rec:g} mm of {need}"))
            else:
                area = wal.thin_area_mm2[kind][limit]
                add(Finding(INFO, kind, f"a speck of {what} {mn:.2f} mm thin{where}, only "
                            f"{area:.1f} mm²: too small to matter, but worth a look in the "
                            "slicer preview"))
        load = "load" in lims.uses
        for c in r.columns[:SHOWN_SPOTS]:
            add(Finding(WARNING, "slender", f"a pillar or fin {c.thickness_mm:.1f} mm thick "
                        f"stands {c.height_mm:.0f} mm free at ({_fmt3(c.at_mm)}): "
                        f"{c.ratio:.0f} : 1, over {profile.slender_ratio:g} : 1: it may wobble "
                        "under the nozzle" + (" and buckle under load" if load else "")
                        + "; make it thicker or shorter, or brace it"))
        if len(r.columns) > SHOWN_SPOTS:
            add(Finding(WARNING, "slender", f"... and {len(r.columns) - SHOWN_SPOTS} more "
                        "slender pillar(s) or fin(s)"))
        for p in r.plates[:SHOWN_SPOTS]:
            add(Finding(WARNING, "sag", f"a plate {p.thickness_mm:.1f} mm thick spans "
                        f"{p.span_mm:.0f} mm at ({_fmt3(p.at_mm)}): {p.ratio:.0f} : 1, over "
                        f"{profile.sag_ratio:g} : 1: under load it may sag; make it thicker "
                        "or put a rib under it"))
        edge = wal.thin_area_mm2["edge"].get("line", 0.0)
        if edge > 0:
            add(Finding(INFO, "edge", f"{edge:.1f} mm² of sharp edges and taper tips thinner "
                        f"than one line ({profile.line_width_mm:g} mm): the slicer leaves "
                        "those off"))
    return r


def lines_held(t: float, profile: Profile) -> int:
    """How many wall lines a wall ``t`` mm thick holds: 0 under the narrowest line,
    else as many as fit with each line squeezed to ``line_squeeze`` of its width."""
    if t < profile.min_line_mm - LIMIT_TOL_MM:
        return 0
    return max(1, int((t + LIMIT_TOL_MM) / (profile.line_width_mm * profile.line_squeeze)))


def held_shares(wal: WallResult, kind: str, need: int) -> list[tuple[int, float]]:
    """``[(n, area mm²), ...]``: the surface of ``kind`` ("wall" or "skin") that holds
    n lines (layers), for n = 0 .. need - 1, then ``need`` for "need or more"."""
    pre = "lines" if kind == "wall" else "layers"
    under = [wal.thin_area_mm2[kind].get(f"{pre}_{k}", 0.0) for k in range(1, need + 1)]
    total = wal.area_mm2.get(kind, 0.0)
    out = [(0, under[0])] + [(k, under[k] - under[k - 1]) for k in range(1, need)]
    return out + [(need, max(0.0, total - under[-1]))]


def layers_held(t: float, profile: Profile) -> int:
    """How many whole layers fit in a floor ``t`` mm thick."""
    return int((t + LIMIT_TOL_MM) / profile.layer_height_mm)


MIN_BED_MM2 = 25.0    # less than this on the bed holds poorly
SHORT_LINES = 2.0     # a spot sticking out no more than this many lines prints as is
SMALL_HOLE_MM = 8.0   # a round hole lying flat up to this diameter prints as is
# A spot at most this much steeper than the profile's limit prints, only rougher: the old
# Fren Studio audit's "45-55° marginal" band. A pot's belly leaning out at 46-48° broke into
# 1780 such spots on one real pot and buried its ten real problems.
GENTLE_DEG = 10.0


def to_fix_spots(ovh: OverhangResult, profile: Profile
                 ) -> tuple[list[tuple[int, Island]], list[tuple[int, Island]]]:
    """The overhang spots over the profile's minimum area, as ``(index, island)``, largest
    first: those that need fixing, and those that print as they are. A floating spot
    counts from the size of one line squared: small, but it starts in the air."""
    fix, fine = [], []
    for k, i in enumerate(ovh.islands):
        least = profile.min_overhang_mm2
        if i.floating:
            least = 0.0 if i.kind == "tip" else min(least, profile.line_width_mm ** 2)
        if i.area_mm2 >= least:
            (fine if spot_hint(i, profile)[0] == INFO else fix).append((k, i))
    return fix, fine


def _fine_reason(i: Island, profile: Profile) -> str:
    """Why a spot that ``spot_hint`` only mentions prints as it is (same order of tests)."""
    if i.steepest_deg <= profile.max_overhang_deg + GENTLE_DEG:
        return "gentle"
    return "hole" if i.kind == "hole" else "short"


def spot_hint(i: Island, profile: Profile) -> tuple[str, str]:
    """``(severity, what to do)`` for one overhang spot, by its kind."""
    reach = i.reach_mm
    if i.kind == "tip":
        return WARNING, ("the lowest point of something hanging down: it starts in the air; "
                         "support, or turn the part")
    if i.floating and i.kind in ("ledge", "slope"):
        return WARNING, "starts in the air: support, or turn the part"
    if i.steepest_deg <= profile.max_overhang_deg + GENTLE_DEG:
        return INFO, (f"at most {profile.max_overhang_deg + GENTLE_DEG:g}°: prints, a little "
                      "rougher underneath")
    if (i.kind in ("ledge", "slope") and reach is not None
            and reach <= SHORT_LINES * profile.line_width_mm):
        return INFO, f"sticks out only {reach:.1f} mm: prints as is"
    if i.kind == "hole":
        d = i.diameter_mm or 0.0
        if d <= SMALL_HOLE_MM:
            return INFO, (f"top of a round hole Ø{d:.1f} lying flat: small enough to print"
                          " as is; a teardrop top makes it clean")
        return WARNING, f"top of a round hole Ø{d:.1f} lying flat: give it a teardrop top"
    if i.kind == "foot":
        return WARNING, (f"rounded bottom edge (R {(i.diameter_mm or 0) / 2:.1f}): use a 45°"
                         " chamfer instead")
    if i.kind == "rounded":
        return WARNING, (f"rounded underside (R {(i.diameter_mm or 0) / 2:.1f}): a 45° "
                         "chamfer under it, or support")
    if reach is None:
        return WARNING, "held nowhere from below: support, or turn the part"
    if i.kind == "ledge":
        return WARNING, (f"flat ledge sticking out {reach:.1f} mm: a 45° chamfer under it, "
                         "or a pillar at its free end to make it a bridge")
    return WARNING, (f"leans out at {i.steepest_deg:.0f}°, {reach:.1f} mm: make it 45° or "
                     "steeper, or a 45° chamfer under it")


TURN_GAIN = 0.7      # another side is suggested when it leaves at most this share to fix
TURN_BED_MM2 = 25.0  # ... and still stands on at least this much


def to_fix_mm2(ovh: OverhangResult, profile: Profile) -> float:
    """Overhang area that needs fixing: spots over the profile's minimum that are more than
    a hint, plus bridges that are too long."""
    spots = sum(i.area_mm2 for _, i in to_fix_spots(ovh, profile)[0])
    return float(spots + sum(b.area_mm2 for b in ovh.long_bridges))


def suggest_pose(mesh: Mesh, profile: Profile, now_mm2: float, *,
                 resolution: float = 1.0) -> dict | None:
    """The side (of ``orient.POSES``) that leaves the least overhang to fix, when it beats
    the part as it is by ``TURN_GAIN``, stands on ``TURN_BED_MM2`` and fits the build
    volume. ``None`` when nothing needs fixing or no side does better."""
    if now_mm2 <= 0:
        return None
    best = None
    for side, rot in POSES.items():
        if side == "as it is":
            continue
        m = orient.turn(mesh, rot)
        lo, hi = m.bounds
        if profile.build_volume_mm and any(s > b for s, b in zip(hi - lo,
                                                                 profile.build_volume_mm)):
            continue
        o = check_overhang(m, profile.max_overhang_deg, bridge_max_mm=profile.bridge_max_mm,
                           resolution=resolution)
        if o.bed_area_mm2 < TURN_BED_MM2:
            continue
        # rounded, so mirror-image sides tie and the first in POSES wins on every machine
        key = (round(to_fix_mm2(o, profile), 1), -round(o.bed_area_mm2, 1))
        if best is None or key < best[0]:
            best = (key, side, o.bed_area_mm2)
    if best is None or best[0][0] > TURN_GAIN * now_mm2:
        return None
    (score, _), side, bed = best
    return {"side": side, "to_fix_mm2": score, "now_mm2": now_mm2, "bed_mm2": bed,
            "rotation": POSES[side].tolist()}


def pose_text(pose: dict) -> str:
    """One line for a suggested side: what is left to fix there, and now."""
    left = (f"only {pose['to_fix_mm2']:.0f} mm² left to fix" if pose["to_fix_mm2"] > 0
            else "nothing left to fix")
    return (f"print it {pose['side']}: {left} (now {pose['now_mm2']:.0f} mm² of overhang "
            "to fix)")


def _fmt3(v) -> str:
    return " × ".join(f"{x:.1f}" for x in v)
