"""Heatmaps: where the overhangs are, and where the walls are thin. Needs matplotlib."""
from __future__ import annotations

import numpy as np

from .lint import Report
from .mesh import Mesh


def heatmaps(mesh: Mesh, report: Report, path: str, *, elev: float = -25.0,
             azim: float = -60.0) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError as e:            # pragma: no cover
        raise SystemExit("will-it-print: --png needs matplotlib: "
                         "pip install 'will-it-print[plot]'") from e

    prof, ovh, wal = report.profile, report.overhang, report.wall
    panels = [("overhang", mesh.tris, _overhang_colors(ovh, prof.max_overhang_deg))]
    if wal is not None and wal.sample_tris is not None:
        panels.append(("wall", wal.sample_tris, _wall_colors(wal.thickness, wal.kind, prof)))
    fig = plt.figure(figsize=(6 * len(panels), 6), dpi=130)
    lo, hi = mesh.bounds
    span = float((hi - lo).max()) / 2.0
    mid = (hi + lo) / 2.0
    for k, (name, tris, colors) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), k + 1, projection="3d")
        shade = 0.55 + 0.45 * np.abs(_unit_normals(tris) @ _view_dir(elev, azim))
        pc = Poly3DCollection(tris, facecolors=colors * shade[:, None], edgecolor="none")
        ax.add_collection3d(pc)
        for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
            setter(c - span, c + span)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(_title(name, report), fontsize=10)
        if name == "overhang":
            _number_spots(ax, mesh, report, _view_dir(elev, azim))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.9, wspace=0.0)
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _number_spots(ax, mesh: Mesh, r: Report, toward_eye: np.ndarray) -> None:
    """Put the spot numbers of the findings on each spot, at its part nearest the eye."""
    from .lint import SHOWN_SPOTS
    ovh = r.overhang
    if ovh.island is None:
        return
    cen = mesh.tris.mean(axis=1)
    big = [k for k, i in enumerate(ovh.islands) if i.area_mm2 >= r.profile.min_overhang_mm2]
    for n, k in enumerate(big[:SHOWN_SPOTS]):
        mine = np.flatnonzero(ovh.island == k)
        at = cen[mine[np.argmax(cen[mine] @ toward_eye)]]
        ax.text(*at, str(n + 1), fontsize=11, fontweight="bold", ha="center",
                va="center", zorder=10,
                bbox={"boxstyle": "circle,pad=0.25", "fc": "white", "ec": "black", "lw": 0.8})


def _title(name: str, r: Report) -> str:
    if name == "overhang":
        return (f"overhang: red > {r.profile.max_overhang_deg:g}° from vertical,\n"
                f"amber within 10° of it, blue = bridge, purple = bridge too long")
    p = r.profile
    return (f"thickness: red under the limit (wall {p.min_wall_mm:g} / floor "
            f"{p.min_skin_mm:g} mm),\namber under recommended, blue = sharp edges")


def _unit_normals(tris: np.ndarray) -> np.ndarray:
    c = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n = np.linalg.norm(c, axis=1, keepdims=True)
    return np.divide(c, n, out=np.zeros_like(c), where=n > 0)


def _view_dir(elev: float, azim: float) -> np.ndarray:
    """Unit vector from the scene toward the eye, as matplotlib's ``view_init`` puts it."""
    e, a = np.radians(elev), np.radians(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


_GREY, _AMBER, _RED, _GREEN, _BLUE, _PURPLE = (np.array(c) for c in
                                              ((0.78, 0.78, 0.76), (0.95, 0.65, 0.15),
                                               (0.85, 0.15, 0.12), (0.45, 0.70, 0.45),
                                               (0.25, 0.45, 0.85), (0.55, 0.25, 0.70)))


def _overhang_colors(ovh, limit: float) -> np.ndarray:
    angle = ovh.angle_deg
    out = np.tile(_GREY, (len(angle), 1))
    a = np.nan_to_num(angle, nan=-1.0)
    out[a > limit - 10.0] = _AMBER
    out[a > limit] = _RED
    if ovh.bridged is not None and ovh.bridge_max_mm is not None:
        on = ovh.bridged >= 0.5
        span = np.nan_to_num(ovh.bridge_span_mm, nan=0.0)
        out[on] = _BLUE
        out[on & (span > ovh.bridge_max_mm)] = _PURPLE
    return out


def _wall_colors(thick: np.ndarray, kind: np.ndarray, prof) -> np.ndarray:
    """Each sample against ITS kind's limits: walls in line widths, skins in layers.
    Edges (taper tips) stay blue: reported, never failed."""
    out = np.tile(_GREY, (len(thick), 1))
    t = np.nan_to_num(thick, nan=np.inf)
    lo = np.where(kind == 1, prof.min_skin_mm, prof.min_wall_mm)
    rec = np.where(kind == 1, prof.recommended_skin_mm, prof.recommended_wall_mm)
    out[t < 2.0 * rec] = _GREEN
    out[t < rec] = _AMBER
    out[t < lo] = _RED
    out[(kind == 2) & (t < prof.line_width_mm)] = _BLUE
    return out
