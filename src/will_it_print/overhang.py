"""How much of the part hangs over air, and how steeply.

THE CONVENTION — all three parts matter, and two runs only compare when both follow it:

1. **The angle is measured from VERTICAL**, like Bambu Studio and PrusaSlicer's support
   threshold: a vertical wall is 0°, a horizontal ceiling 90°. For a down-facing triangle
   with unit normal n that is ``asin(-n_z)``. The other obvious reading, from the bed
   (``acos(-n_z)``), gives 90° minus this and makes a good part look terrible.
2. **Only down-facing triangles count** (``n_z < 0``), weighted by AREA, not by count: a
   mesh refines unevenly, so counting triangles would make the answer depend on the export
   tolerance.
3. **Triangles lying on the bed are left out.** The flat underside the part stands on is a
   90° "overhang" that needs no support. A triangle is on the bed when all of it sits within
   ``bed_eps`` (default 0.02 mm) of the part's lowest point.

BRIDGES. Given ``bridge_max_mm``, flat ceilings held at both ends are found first
(``bridge.py``) and their bridged area is taken OUT of the steep area: a slicer prints them
without support. The angle bands still show the raw geometry. A bridge longer than the limit
is reported by ``lint`` on its own, not hidden.

SPOTS. What is left steep is grouped into SPOTS (``Island``): steep triangles sharing an
edge belong together. Each spot gets its area, its steepest angle, where it is, and its
REACH: how far it sticks out sideways (in plan view) from the nearest rim edge that is held
from below (same rule as for bridges). A lip that hangs out 4 mm has a reach of 4 mm,
however wide it runs round the part. ``lint`` decides which spots are too small to matter.
A ceiling triangle that is only partly bridged is split first, so what sticks out beside a
bridge is a spot of its own.

TIPS. A wedge or cone hanging down can be steep enough everywhere and still start in the
air: its first layer has nothing under it. Every lowest point of the surface (nothing
lower within ``TIP_MM`` of height along it) with air below and off the bed starts in the
air. The spot it lies in is marked ``floating``; where it lies in none, it is a spot of its
own, of kind ``tip``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .bodies import split_mixed
from .bridge import (
    CEILING_TILT_DEG,
    Bridge,
    BridgeMap,
    across_bodies,
    find_bridges,
    patches,
    rim,
)
from .manifold import _labels
from .mesh import Mesh, neighbours, weld
from .wall import SPECK_MM2, refine_tracked

# What a spot looks like decides what fixes it. Told apart by the spot's normals:
KINDS = {
    "ledge": "flat, within 10° of horizontal: the underside of something sticking out",
    "slope": "flat-ish, leaning out between the limit and 80°",
    "hole": "curved round a horizontal axis, hollow from below: the top of a round hole "
            "lying flat",
    "rounded": "curved round a horizontal axis, bulging down: a rounded underside",
    "foot": "a rounded underside that reaches down to the bed: a filleted bottom edge",
    "tip": "the lowest point of something hanging down with steep flanks: starts in the air",
}
CURVED_SPREAD_DEG = 15.0    # a spot whose tilt varies more than this may be a curve
_LEVEL = 1e-3               # mm; points this close in height are level
AXIS_TOLERANCE = 0.2        # |n · axis| for every normal, for a curve round that axis
BED_EPS_MM = 0.02           # a triangle within this of the lowest point is on the bed
TIP_MM = 1.0                # a tip hangs down at least this far
FOOT_MM = 0.5               # a rounded spot starting this close to the bed is a foot


@dataclass(frozen=True)
class Island:
    """One spot of steep overhang: steep triangles that share edges."""
    area_mm2: float
    steepest_deg: float
    at_mm: list[float]        # a point of the spot, near its middle
    z_mm: float               # its lowest point, above the bed
    reach_mm: float | None    # how far it sticks out from a held edge; None: held nowhere
    floating: bool = False    # nothing below its lowest point: starts in the air
    kind: str = "slope"       # ledge, slope, hole, rounded, foot or tip: see KINDS
    diameter_mm: float | None = None   # hole, rounded, foot: the diameter of the curve

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class OverhangResult:
    max_angle_deg: float          # the profile's limit
    bands_deg: list[float]        # band edges, rising, from vertical
    band_area_mm2: list[float]    # len(bands) + 1 values: <= first edge, ..., > last edge
    down_area_mm2: float          # all down-facing area off the bed
    bed_area_mm2: float           # area resting on the bed (the first layer's footprint)
    steep_area_mm2: float         # steeper than max_angle_deg, bridges taken out
    steepest_deg: float           # steepest down-facing angle off the bed, bridges left out
    islands: list[Island] = field(default_factory=list)   # largest first
    bridge_max_mm: float | None = None    # None: bridges were not looked for
    bridges: list[Bridge] = field(default_factory=list)   # longest first
    bridged_area_mm2: float = 0.0
    angle_deg: np.ndarray | None = field(default=None, repr=False, compare=False)
    # per triangle: angle from vertical for down-facing triangles off the bed, NaN otherwise
    bridged: np.ndarray | None = field(default=None, repr=False, compare=False)
    # per triangle: share of its area printed as a bridge, 0..1
    bridge_span_mm: np.ndarray | None = field(default=None, repr=False, compare=False)
    # per triangle: longest bridge crossing through it, NaN if none
    island: np.ndarray | None = field(default=None, repr=False, compare=False)
    # per triangle: index into ``islands``, -1 when not part of one
    mesh: Mesh | None = field(default=None, repr=False, compare=False)
    # the triangles these arrays are about: the input, some of them split

    @property
    def long_bridges(self) -> list[Bridge]:
        if self.bridge_max_mm is None:
            return []
        return [b for b in self.bridges if b.span_mm > self.bridge_max_mm]

    def to_dict(self) -> dict:
        skip = {"angle_deg", "bridged", "bridge_span_mm", "bridges", "island", "islands",
                "mesh"}
        d = {k: v for k, v in self.__dict__.items() if k not in skip}
        d["bridges"] = [b.to_dict() for b in self.bridges]
        d["islands"] = [i.to_dict() for i in self.islands]
        d["steep_share"] = self.steep_area_mm2 / self.down_area_mm2 if self.down_area_mm2 else 0.0
        return d


def check_overhang(mesh: Mesh, max_angle_deg: float = 45.0, *,
                   bands_deg: tuple[float, ...] | None = None,
                   bed_eps: float = BED_EPS_MM, bridge_max_mm: float | None = None,
                   resolution: float = 1.0) -> OverhangResult:
    """``bridge_max_mm`` turns on the bridge search (``resolution``: its sample size)."""
    bands = sorted(bands_deg) if bands_deg else [max_angle_deg, max_angle_deg + 10.0]
    if bridge_max_mm is not None:
        mesh, bm = _bridges(mesh, max_angle_deg, bed_eps, resolution)
    n, a, t = mesh.normals, mesh.areas, mesh.tris
    z_bed = float(t[:, :, 2].min()) if len(t) else 0.0
    on_bed = t[:, :, 2].max(axis=1) <= z_bed + bed_eps
    down = (n[:, 2] < 0) & (a > 0)
    if mesh.buried is not None:
        down &= ~mesh.buried
    over = down & ~on_bed
    angle = np.full(len(t), np.nan)
    angle[over] = np.degrees(np.arcsin(np.clip(-n[over, 2], 0.0, 1.0)))
    band_of = np.searchsorted(np.asarray(bands), angle[over], side="left")
    band_area = np.bincount(band_of, weights=a[over], minlength=len(bands) + 1)
    if bridge_max_mm is not None:
        bridged, bridges, span = bm.bridged, bm.bridges, bm.span_mm
    else:
        bridged, bridges, span = np.zeros(len(t)), [], np.full(len(t), np.nan)
    loose = 1.0 - bridged
    steep_all = over & (angle > max_angle_deg)
    steep = steep_all & (bridged < 0.5)          # where the leftover overhang is
    shown = over & (bridged < 0.999)
    islands, island = _islands(mesh, steep, angle, loose, over & steep_all, z_bed, resolution)
    _add_tips(mesh, islands, island, angle, steep_all, z_bed, bed_eps)
    return OverhangResult(
        max_angle_deg=float(max_angle_deg), bands_deg=[float(b) for b in bands],
        band_area_mm2=[float(x) for x in band_area],
        down_area_mm2=float(a[over].sum()), bed_area_mm2=float(a[down & on_bed].sum()),
        steep_area_mm2=float((a * loose)[steep_all].sum()),
        steepest_deg=float(np.nanmax(angle[shown])) if shown.any() else 0.0,
        islands=islands,
        bridge_max_mm=None if bridge_max_mm is None else float(bridge_max_mm),
        bridges=bridges, bridged_area_mm2=float((a * bridged).sum()),
        angle_deg=angle, bridged=bridged, bridge_span_mm=span, island=island,
        mesh=mesh)


def _bridges(mesh: Mesh, max_angle_deg: float, bed_eps: float, resolution: float
             ) -> tuple[Mesh, BridgeMap]:
    """The bridges, and the mesh with every partly bridged triangle split along the border."""
    first = find_bridges(mesh, max_overhang_deg=max_angle_deg, bed_eps=bed_eps,
                         resolution=resolution)
    if not first.bridges:
        return mesh, first

    def share(m: Mesh, rows: np.ndarray, origin: np.ndarray) -> np.ndarray:
        return (first.bridged.copy() if len(rows) == len(first.bridged) and m is mesh
                else first.judge(m.tris[rows], origin, resolution)[0])

    # a border that leaves less than half a sample on one side is not worth a split
    split, origin = split_mixed(mesh, share, resolution, 0.25 * resolution ** 2)
    if split is mesh:
        return mesh, first
    bridged, span = first.bridged[origin], first.span_mm[origin]
    cut = np.bincount(origin, minlength=len(mesh))[origin] > 1      # the rest is as it was
    bridged[cut], span[cut] = first.judge(split.tris[cut], origin[cut], resolution)
    return split, BridgeMap(first.bridges, bridged, span)


def _add_tips(mesh: Mesh, islands: list[Island], island: np.ndarray, angle: np.ndarray,
              steep: np.ndarray, z_bed: float, bed_eps: float) -> None:
    """Find what starts in the air: mark its spot ``floating``, or add a ``tip`` to
    ``islands`` and ``island`` (both in place)."""
    if not len(mesh):
        return
    verts, faces = weld(mesh)
    z, n_vert = verts[:, 2], len(verts)
    a = faces.ravel()
    b, c = faces[:, [1, 2, 0]].ravel(), faces[:, [2, 0, 1]].ravel()
    lowest = np.full(n_vert, np.inf)
    np.minimum.at(lowest, a, np.minimum(z[b], z[c]))
    # Which side of a lowest point is material? The normals round it, each weighted by its
    # triangle's angle there, add up to a direction out of the material.
    u, v = verts[b] - verts[a], verts[c] - verts[a]
    size = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    cos = np.divide((u * v).sum(axis=1), size, out=np.ones(len(a)), where=size > 0)
    out_z = np.bincount(a, np.arccos(np.clip(cos, -1.0, 1.0))
                        * np.repeat(mesh.normals[:, 2], 3), n_vert)
    seen = np.bincount(a, np.repeat(steep, 3), n_vert) > 0       # in a spot or a bridge
    meets = np.zeros(n_vert, dtype=bool)                         # rests against another body
    if mesh.buried is not None:
        meets = np.bincount(a, np.repeat(mesh.buried, 3), n_vert) > 0
    start = np.flatnonzero((lowest >= z - _LEVEL) & (out_z < 0) & (z > z_bed + bed_eps)
                           & np.isfinite(lowest))
    if not len(start):
        return
    shell, n_shell = _labels(faces, n_vert)
    crumb = np.zeros(n_vert, dtype=bool)                         # too small to be printed
    crumb[faces] = (np.bincount(shell, mesh.areas, n_shell) < SPECK_MM2)[shell][:, None]
    order = np.argsort(a, kind="stable")
    first = np.searchsorted(a[order], np.arange(n_vert + 1))
    done = np.zeros(n_vert, dtype=bool)
    for s in start[np.argsort(z[start], kind="stable")]:
        if done[s] or crumb[s]:
            continue
        patch, todo, tip = {int(s)}, [int(s)], True
        while todo and tip:
            rows = order[first[todo[-1]]:first[todo.pop() + 1]]
            for w in np.concatenate([b[rows], c[rows]]).tolist():
                if z[w] < z[s] - _LEVEL:
                    tip = False
                    break
                if w not in patch and z[w] <= z[s] + TIP_MM:
                    patch.add(w)
                    todo.append(w)
        level = [w for w in patch if z[w] <= z[s] + _LEVEL]
        done[level] = True
        if not tip or meets[level].any():
            continue
        tris = np.unique(np.concatenate([order[first[w]:first[w + 1]] for w in level]) // 3)
        spots = np.unique(island[tris])
        for k in spots[spots >= 0]:
            islands[k] = replace(islands[k], floating=True)
        if spots[-1] >= 0 or seen[level].any():
            continue
        tris = tris[(mesh.normals[tris, 2] < 0) & (island[tris] < 0)]
        if not len(tris):
            continue
        island[tris] = len(islands)
        islands.append(Island(
            area_mm2=float((mesh.areas[tris] * -mesh.normals[tris, 2]).sum()),
            steepest_deg=float(np.nanmax(angle[tris])),
            at_mm=[float(x) for x in verts[level].mean(axis=0)],
            z_mm=float(z[s] - z_bed), reach_mm=None, floating=True, kind="tip"))


def _islands(mesh: Mesh, steep: np.ndarray, angle: np.ndarray, loose: np.ndarray,
             hangs: np.ndarray, z_bed: float, resolution: float
             ) -> tuple[list[Island], np.ndarray]:
    island = np.full(len(mesh), -1)
    if not steep.any():
        return [], island
    t, a = mesh.tris, mesh.areas
    verts, faces = weld(mesh)
    nb = neighbours(faces, verts)
    # What holds a spot from the side: another body with material below, or the bridge it
    # sticks out from, laid down in the same layer (of its own body or another).
    rests, joins = across_bodies(mesh, steep, nb, hangs)
    for k in range(3):
        rests[:, k] |= steep & (nb[:, k] >= 0) & (hangs & ~steep)[nb[:, k]]
    carried = (joins >= 0) & ~steep[joins]
    rests |= carried
    joins = np.where(carried, -1, joins)
    label = patches(steep, nb, joins)
    si = np.flatnonzero(steep)
    found = []
    for lab in np.unique(label[si]):
        spot = si[label[si] == lab]
        w = a[spot] * loose[spot]
        cen = t[spot].mean(axis=1)
        mid = (cen * a[spot, None]).sum(axis=0) / max(a[spot].sum(), 1e-30)
        at = cen[np.argmin(np.linalg.norm(cen - mid, axis=1))]
        seg_a, seg_b, held = rim(spot, steep, nb, faces, verts, hangs, bed_z=z_bed,
                                 rests=rests, joins=joins)
        reach = None
        if held.any():
            small, _ = refine_tracked(t[spot], resolution)
            pts = np.unique(small.reshape(-1, 3)[:, :2], axis=0)
            reach = float(_dist_to_segments(pts, seg_a[held, :2], seg_b[held, :2]).max())
        z_low = float(t[spot][:, :, 2].min() - z_bed)
        kind, diam = _kind(mesh.normals[spot], cen, a[spot], angle[spot], z_low)
        found.append((spot, Island(area_mm2=float(w.sum()),
                                   steepest_deg=float(np.nanmax(angle[spot])),
                                   at_mm=[float(x) for x in at],
                                   z_mm=z_low, reach_mm=reach, kind=kind,
                                   diameter_mm=diam)))
    found.sort(key=lambda f: -f[1].area_mm2)
    for k, (spot, _) in enumerate(found):
        island[spot] = k
    return [f[1] for f in found], island


def _kind(n: np.ndarray, c: np.ndarray, w: np.ndarray, tilt: np.ndarray,
          z_low: float) -> tuple[str, float | None]:
    """Which of ``KINDS`` a spot is, and the diameter of its curve if it is one.

    A curve round a horizontal axis has every normal at right angles to that axis: the
    axis is the direction the normals have least of. Projected along it, each triangle
    centre ``p`` lies at ``r`` from the axis along its normal: ``centre = p + r n``, solved
    for ``centre`` and ``r`` by least squares. ``r > 0``: the normals point to the axis,
    the surface is hollow (a hole). ``r < 0``: it bulges (a rounded underside)."""
    if float(tilt.max() - tilt.min()) > CURVED_SPREAD_DEG:
        m = (n * w[:, None]).T @ n
        axis = np.linalg.eigh(m)[1][:, 0]
        if abs(axis[2]) < AXIS_TOLERANCE and np.abs(n @ axis).max() < AXIS_TOLERANCE:
            u = np.cross(axis, [0.0, 0.0, 1.0])
            u /= np.linalg.norm(u)
            v = np.cross(u, axis)
            pu, pv, nu, nv = c @ u, c @ v, n @ u, n @ v
            k = len(n)
            a = np.zeros((2 * k, 3))
            a[:k, 0], a[k:, 1] = 1.0, 1.0
            a[:k, 2], a[k:, 2] = -nu, -nv
            sol = np.linalg.lstsq(a, np.concatenate([pu, pv]), rcond=None)[0]
            r = float(sol[2])
            if r > 0:
                return "hole", 2.0 * r
            return ("foot" if z_low < FOOT_MM else "rounded"), -2.0 * r
    mean_tilt = float((tilt * w).sum() / max(w.sum(), 1e-30))
    return ("ledge" if mean_tilt >= 90.0 - CEILING_TILT_DEG else "slope"), None


def _dist_to_segments(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each 2-D point, the distance to the nearest of the segments a -> b."""
    out = np.full(len(p), np.inf)
    e = b - a
    ee = np.maximum((e * e).sum(axis=1), 1e-30)
    chunk = max(1, 2_000_000 // max(1, len(a)))
    for s in range(0, len(p), chunk):
        q = p[s:s + chunk, None, :] - a[None, :, :]
        u = np.clip((q * e).sum(axis=2) / ee, 0.0, 1.0)
        d = np.linalg.norm(q - u[..., None] * e, axis=2)
        out[s:s + chunk] = d.min(axis=1)
    return out
