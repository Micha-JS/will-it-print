"""The report card: the part in grey, only what needs fixing coloured and circled, and a
numbered table beside it saying what was measured and what to do. Needs matplotlib.

Red is what must be fixed (an error), amber what should be (a warning). Anything the
checks only mention (an info line) stays grey: it prints as it is.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lint import (
    ERROR,
    MIN_BED_MM2,
    OK,
    SHOWN_SPOTS,
    SKIPPED,
    WARNING,
    Report,
    layers_held,
    lines_held,
    pose_text,
    spot_hint,
    thin_severity,
    to_fix_spots,
)
from .mesh import Mesh
from .overhang import BED_EPS_MM
from .wall import refine_tracked

DRAWN_PIECES = 40       # triangles are drawn no larger than this share of the part
SHOWN_ROWS = 6          # table rows on the card; the rest are counted below it
ROW_H = 0.1             # height of a row, in figure heights: three lines of text fit

_GREY = np.array((0.80, 0.80, 0.78))
_RED = np.array((0.86, 0.16, 0.13))
_AMBER = np.array((0.96, 0.62, 0.10))
_GREEN = np.array((0.20, 0.55, 0.30))
_SEV = {ERROR: _RED, WARNING: _AMBER}

KIND_TITLE = {"tip": "Starts in the air", "ledge": "Ledge in the air",
              "slope": "Overhang too steep",
              "hole": "Round hole lying flat", "rounded": "Rounded underside",
              "foot": "Rounded bottom edge"}
KIND_FIX = {"tip": "support, or turn the part",
            "ledge": "45° chamfer under it, or a pillar at its end → a bridge",
            "slope": "make it 45° or steeper, or a chamfer under it",
            "hole": "give it a teardrop top (a 45° point)",
            "rounded": "a 45° chamfer under it, or support",
            "foot": "a 45° chamfer instead of the rounding"}
_OTHER_TITLE = {"manifold": "Mesh not clean", "size": "Size",
                "overhang": "More overhang spots", "bridge": "More long bridges",
                "slender": "More slender parts", "slice": "The slicer says"}


@dataclass
class Problem:
    """One row of the card, and where on the part it is."""
    severity: str                       # ERROR or WARNING
    title: str
    measured: str = ""
    limit: str = ""
    fix: str = ""
    tris: np.ndarray | None = None      # mask over the mesh triangles to colour
    samples: np.ndarray | None = None   # mask over the wall samples to colour
    points: np.ndarray | None = None    # (k, 3) candidates for the ring; none: no ring


def problems(mesh: Mesh, r: Report) -> list[Problem]:
    """What the card shows, errors first: thin walls and floors, overhang spots and long
    bridges with their place on the part, too little on the bed, then the findings that
    have no place (mesh, size, slicer)."""
    prof, ovh, wal = r.profile, r.overhang, r.wall
    mesh = r.mesh or mesh
    rows: list[Problem] = []
    cen = mesh.tris.mean(axis=1)

    if wal is not None and wal.sample_tris is not None:
        t = np.nan_to_num(wal.thickness, nan=np.inf)
        scen = wal.sample_tris.mean(axis=1)
        for code, name, title, lo, rec in (
                (0, "wall", "Wall too thin", r.limits.min_wall_mm,
                 r.limits.recommended_wall_mm),
                (1, "skin", "Floor / roof too thin", r.limits.min_skin_mm,
                 r.limits.recommended_skin_mm)):
            judged = thin_severity(wal, name, lo, rec)
            if judged is None or judged[0] not in _SEV:
                continue
            sev, word = judged
            lim = lo if word == "min" else rec
            bad = (wal.kind == code) & (t < lim)
            tmin = float(t[bad].min())
            if name == "wall":
                held, need, unit = lines_held(tmin, prof), r.limits.wall_lines, "lines"
            else:
                held, need, unit = layers_held(tmin, prof), r.limits.floor_layers, "layers"
            rows.append(Problem(sev, title, f"{tmin:.2f} mm = {held} {unit}",
                                f"min {lim:.2f} mm ({r.limits.label})",
                                f"make it {rec:.2f} mm ({need} {unit}) or thicker",
                                samples=bad, points=scen[bad & (t <= tmin + 0.05)]))

    for k, i in to_fix_spots(ovh, prof)[0][:SHOWN_SPOTS]:
        sev, _ = spot_hint(i, prof)
        title, fix = KIND_TITLE[i.kind], KIND_FIX[i.kind]
        measured, limit = f"{i.steepest_deg:.0f}°", f"max {prof.max_overhang_deg:g}°"
        if i.kind == "hole":
            measured, limit = f"Ø {i.diameter_mm:.1f} mm", "Ø 8 mm prints as is"
        elif i.kind == "tip":
            measured, limit = f"{i.z_mm:.1f} mm up", "on the bed"
        elif i.kind in ("foot", "rounded"):
            measured = f"R {i.diameter_mm / 2:.1f} mm"
        elif i.reach_mm is None:
            title, fix = "Hangs in the air", "support, or turn the part"
        else:
            measured += f", {i.reach_mm:.1f} mm out"
        mask = ovh.island == k
        rows.append(Problem(sev, title, measured, limit, fix, tris=mask, points=cen[mask]))

    for c in r.columns[:SHOWN_SPOTS]:
        rows.append(Problem(WARNING, "Too slender", f"{c.ratio:.0f} : 1",
                            f"max {prof.slender_ratio:g} : 1",
                            f"{c.height_mm:.0f} mm tall, {c.thickness_mm:.1f} mm thick: "
                            "thicker, shorter or braced", points=np.array([c.at_mm])))
    for pl in r.plates[:SHOWN_SPOTS]:
        rows.append(Problem(WARNING, "Plate may sag", f"{pl.ratio:.0f} : 1",
                            f"max {prof.sag_ratio:g} : 1",
                            f"{pl.span_mm:.0f} mm span, {pl.thickness_mm:.1f} mm thick: "
                            "thicker, or a rib under it", points=np.array([pl.at_mm])))

    if ovh.long_bridges:
        long = np.nan_to_num(ovh.bridge_span_mm, nan=0.0) > prof.bridge_max_mm
        for b in ovh.long_bridges[:3]:
            rows.append(Problem(WARNING, "Bridge too long", f"{b.span_mm:.0f} mm",
                                f"max {prof.bridge_max_mm:g} mm",
                                "a pillar in the middle, or an arch", tris=long,
                                points=np.array([b.at_mm])))

    if ovh.bed_area_mm2 < MIN_BED_MM2:
        z = mesh.tris[:, :, 2]
        flat = (z.max(axis=1) <= z.min() + BED_EPS_MM) & (mesh.normals[:, 2] < 0)
        none = ovh.bed_area_mm2 <= 0
        rows.append(Problem(ERROR if none else WARNING, "Bed contact",
                            "none" if none else f"{ovh.bed_area_mm2:.1f} mm²",
                            f"min {MIN_BED_MM2:g} mm²",
                            "a flat bottom face, or turn the part" if none
                            else "a brim, or turn the part", tris=flat,
                            points=cen[flat] if flat.any()
                            else mesh.tris.reshape(-1, 3)[[z.argmin()]]))

    for f in r.findings:
        placeless = (f.check in ("manifold", "size", "slice")
                     or f.message.startswith("..."))
        if f.severity in _SEV and placeless:
            rows.append(Problem(f.severity, _OTHER_TITLE.get(f.check, "Other"), fix=f.message))

    rows.sort(key=lambda p: p.severity != ERROR)
    return rows


class PlotError(RuntimeError):
    """The card cannot be drawn: no matplotlib, or a file it cannot write."""


def check_target(path: str) -> None:
    """PlotError when ``path`` is no place for a card; asked before the long checks run."""
    plt = _pyplot()
    known = plt.figure().canvas.get_supported_filetypes()
    plt.close()
    kind = Path(path).suffix.lstrip(".").lower() or "png"
    if kind not in known:
        raise PlotError(f"{path}: cannot write .{kind}; use .png")
    if not Path(path).absolute().parent.is_dir():
        raise PlotError(f"{path}: the folder does not exist")


def card(mesh: Mesh, r: Report, path: str, *, title: str | None = None,
         elev: float = -20.0, azim: float = -60.0) -> None:
    """Write the report card for one part to ``path`` (PNG)."""
    plt = _pyplot()
    rows = problems(mesh, r)
    shown = rows[:SHOWN_ROWS]
    fig = plt.figure(figsize=(14, 6.2), dpi=120)
    draw_part(fig, [-0.02, -0.04, 0.46, 0.92], mesh, r, shown, elev=elev, azim=azim)

    n_err = sum(p.severity == ERROR for p in rows)
    n_warn = len(rows) - n_err
    if n_err:
        verdict, vc = "Will not print well", _RED * 0.85
    elif n_warn:
        verdict, vc = "Prints, with care", _AMBER * 0.85
    else:
        verdict, vc = "Ready to print", _GREEN
    fig.text(0.03, 0.94, verdict, fontsize=22, fontweight="bold", color=vc)
    sub = [s for s in (title, f"{r.profile.printer}, {r.profile.material}") if s]
    if n_err:
        sub.append(f"{n_err} must fix")
    if n_warn:
        sub.append(f"{n_warn} should fix")
    fig.text(0.03, 0.895, "  ·  ".join(sub), fontsize=10.5, color="0.35",
             parse_math=False)          # a $ in a file name is a $

    # one chip per group: its title in the colour of its worst finding
    chip = {ERROR: _RED * 0.85, WARNING: _AMBER * 0.9, OK: _GREEN, SKIPPED: np.full(3, 0.6)}
    x = 0.44
    for g in r.groups():
        label = g["title"] + (" (not checked)" if g["status"] == SKIPPED else "")
        t = fig.text(x, 0.885, label, fontsize=9.5, color="white", fontweight="bold",
                     va="center", bbox={"boxstyle": "round,pad=0.35", "fc": chip[g["status"]],
                                        "ec": "none"})
        fig.canvas.draw()
        box = t.get_window_extent().transformed(fig.transFigure.inverted())
        x = box.x1 + 0.012

    x0, y = 0.44, 0.80
    cx = {"title": 0.03, "measured": 0.19, "limit": 0.30, "fix": 0.385}
    for dx, head in ((0.0, "#"), (cx["title"], "Problem"), (cx["measured"], "Measured"),
                     (cx["limit"], "Limit"), (cx["fix"], "What to do")):
        fig.text(x0 + dx, y, head, fontsize=10, color="0.45", fontweight="bold")
    y -= 0.02
    fig.add_artist(plt.Line2D([x0, 0.985], [y, y], color="0.75", lw=1))
    for n, p in enumerate(shown):
        y -= ROW_H / 2
        c = _SEV[p.severity] * 0.8
        fig.text(x0 + 0.006, y, str(n + 1), fontsize=12, fontweight="bold", color="white",
                 va="center", ha="center",
                 bbox={"boxstyle": "circle,pad=0.3", "fc": c, "ec": "none"})
        fig.text(x0 + cx["title"], y, "\n".join(textwrap.wrap(p.title, 20)), fontsize=11.5,
                 fontweight="bold", va="center")
        fig.text(x0 + cx["measured"], y, p.measured, fontsize=11, va="center", color=c)
        fig.text(x0 + cx["limit"], y, "\n".join(textwrap.wrap(p.limit, 13)), fontsize=10.5,
                 va="center", color="0.4")
        # a finding without numbers (a broken mesh, the slicer) has those columns for its text
        col, width = ("fix", 25) if p.measured or p.limit else ("measured", 55)
        fig.text(x0 + cx[col], y, "\n".join(_wrap(p.fix, width)), fontsize=10.5,
                 va="center", linespacing=1.2, parse_math=False)
        y -= ROW_H / 2
        fig.add_artist(plt.Line2D([x0, 0.985], [y, y], color="0.9", lw=0.8))
    if len(rows) > len(shown):
        fig.text(x0, y - 0.03, f"+ {len(rows) - len(shown)} more: see the text report",
                 fontsize=10.5, color="0.35")
    if not rows:
        fig.text(x0, y - 0.08, "Nothing to fix.", fontsize=13)
    if r.pose:
        fig.text(x0, 0.105, f"Tip: {pose_text(r.pose)}.", fontsize=11, color=_GREEN,
                 fontweight="bold")
    fig.text(x0, 0.06, "red = must fix  ·  amber = should fix  ·  grey = fine",
             fontsize=9.5, color="0.45")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def draw_part(fig, rect, mesh: Mesh, r: Report, rows: list[Problem], *,
              elev: float = -20.0, azim: float = -60.0, ring_px: float = 34,
              badge: float = 12):
    """Draw the part into ``rect`` of ``fig``: grey, with each row's area in its colour
    and a ring (numbered when ``badge`` is a font size) round its point nearest the eye."""
    from matplotlib.patches import Ellipse
    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    eye = _view_dir(elev, azim)
    tris, col = _coloured(r.mesh or mesh, r, rows)
    if r.manifold.watertight and r.manifold.volume_mm3 > 0:     # the back cannot be seen
        front = _unit_normals(tris) @ eye > 0
        tris, col = tris[front], col[front]
    shade = 0.6 + 0.4 * np.abs(_unit_normals(tris) @ eye)
    ax = fig.add_axes(rect, projection="3d")
    # no antialiasing: matplotlib has no depth test, and soft edges let the back show
    ax.add_collection3d(Poly3DCollection(tris, facecolors=col * shade[:, None],
                                         edgecolor="none", linewidth=0, antialiased=False))
    lo, hi = mesh.bounds
    span, mid = float((hi - lo).max()) / 2.0, (hi + lo) / 2.0
    for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
        setter(c - span, c + span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    # rings go on in figure coordinates, on top: 3-D markers would show through the part
    fig.canvas.draw()
    w, h = fig.get_size_inches() * fig.dpi
    rw, rh = ring_px / w, ring_px / h
    for n, p in enumerate(rows):
        if p.points is None or not len(p.points):
            continue
        at = p.points[np.argmax(p.points @ eye)]
        x, y, _ = proj3d.proj_transform(*at, ax.get_proj())
        fx, fy = fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
        c = _SEV[p.severity] * 0.8
        for ec, lw in ((c, 3.2), ("white", 1.0)):
            fig.add_artist(Ellipse((fx, fy), 2 * rw, 2 * rh, transform=fig.transFigure,
                                   fill=False, ec=ec, lw=lw))
        if badge:
            fig.text(fx + rw * 0.75, fy + rh * 0.75, str(n + 1), fontsize=badge,
                     fontweight="bold", color="white", ha="center", va="center",
                     bbox={"boxstyle": "circle,pad=0.25", "fc": c, "ec": "white", "lw": 1.2})
    return ax


def _wrap(text: str, width: int) -> list[str]:
    """At most three lines; an … says that there was more."""
    return textwrap.wrap(text, width, max_lines=3, placeholder=" …")


def _coloured(mesh: Mesh, r: Report, rows: list[Problem]) -> tuple[np.ndarray, np.ndarray]:
    """The triangles to draw and their colours. Where a thin wall is marked, the wall check's
    small samples are drawn, so a thin band shows; the rest is cut only as fine as
    matplotlib needs to sort front from back."""
    wal = r.wall
    fine = np.zeros(len(mesh), dtype=bool)
    if wal is not None and wal.sample_tris is not None:
        for p in rows:
            if p.samples is not None:
                fine[wal.sample_parent[p.samples]] = True
    lo, hi = mesh.bounds
    rest = np.flatnonzero(~fine)
    tris, parent = refine_tracked(mesh.tris[rest], float((hi - lo).max()) / DRAWN_PIECES)
    parent = rest[parent]
    n = len(tris)
    if fine.any():
        shown = np.flatnonzero(fine[wal.sample_parent])
        tris = np.concatenate([tris, wal.sample_tris[shown]])
        parent = np.concatenate([parent, wal.sample_parent[shown]])
    col = np.tile(_GREY, (len(tris), 1))
    for p in rows:
        if p.samples is not None and fine.any():
            col[n:][p.samples[shown]] = _SEV[p.severity]
        if p.tris is not None:
            col[p.tris[parent]] = _SEV[p.severity]
    return tris, col


def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:            # pragma: no cover
        raise PlotError("needs matplotlib: pip install 'will-it-print[plot]'") from e
    return plt


def _unit_normals(tris: np.ndarray) -> np.ndarray:
    c = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n = np.linalg.norm(c, axis=1, keepdims=True)
    return np.divide(c, n, out=np.zeros_like(c), where=n > 0)


def _view_dir(elev: float, azim: float) -> np.ndarray:
    """Unit vector from the scene toward the eye, as matplotlib's ``view_init`` puts it."""
    e, a = np.radians(elev), np.radians(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
