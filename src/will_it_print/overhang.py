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
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .bridge import CEILING_TILT_DEG, Bridge, find_bridges, patches, rim
from .mesh import Mesh, neighbours, weld
from .wall import refine_tracked

# What a spot looks like decides what fixes it. Told apart by the spot's normals:
KINDS = {
    "ledge": "flat, within 10° of horizontal: the underside of something sticking out",
    "slope": "flat-ish, leaning out between the limit and 80°",
    "hole": "curved round a horizontal axis, hollow from below: the top of a round hole "
            "lying flat",
    "rounded": "curved round a horizontal axis, bulging down: a rounded underside",
    "foot": "a rounded underside that reaches down to the bed: a filleted bottom edge",
}
CURVED_SPREAD_DEG = 15.0    # a spot whose tilt varies more than this may be a curve
AXIS_TOLERANCE = 0.2        # |n · axis| for every normal, for a curve round that axis
BED_EPS_MM = 0.02           # a triangle within this of the lowest point is on the bed
FOOT_MM = 0.5               # a rounded spot starting this close to the bed is a foot


@dataclass(frozen=True)
class Island:
    """One spot of steep overhang: steep triangles that share edges."""
    area_mm2: float
    steepest_deg: float
    at_mm: list[float]        # a point of the spot, near its middle
    z_mm: float               # its lowest point, above the bed
    reach_mm: float | None    # how far it sticks out from a held edge; None: held nowhere
    kind: str = "slope"       # ledge, slope, hole, rounded or foot: see KINDS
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

    @property
    def long_bridges(self) -> list[Bridge]:
        if self.bridge_max_mm is None:
            return []
        return [b for b in self.bridges if b.span_mm > self.bridge_max_mm]

    def to_dict(self) -> dict:
        skip = {"angle_deg", "bridged", "bridge_span_mm", "bridges", "island", "islands"}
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
    n, a, t = mesh.normals, mesh.areas, mesh.tris
    z_bed = float(t[:, :, 2].min()) if len(t) else 0.0
    on_bed = t[:, :, 2].max(axis=1) <= z_bed + bed_eps
    down = (n[:, 2] < 0) & (a > 0)
    over = down & ~on_bed
    angle = np.full(len(t), np.nan)
    angle[over] = np.degrees(np.arcsin(np.clip(-n[over, 2], 0.0, 1.0)))
    band_of = np.searchsorted(np.asarray(bands), angle[over], side="left")
    band_area = np.bincount(band_of, weights=a[over], minlength=len(bands) + 1)
    if bridge_max_mm is not None:
        bm = find_bridges(mesh, max_overhang_deg=max_angle_deg, bed_eps=bed_eps,
                          resolution=resolution)
        bridged, bridges, span = bm.bridged, bm.bridges, bm.span_mm
    else:
        bridged, bridges, span = np.zeros(len(t)), [], np.full(len(t), np.nan)
    loose = 1.0 - bridged
    steep_all = over & (angle > max_angle_deg)
    steep = steep_all & (bridged < 0.5)          # where the leftover overhang is
    shown = over & (bridged < 0.999)
    islands, island = _islands(mesh, steep, angle, loose, over & steep_all, z_bed, resolution)
    return OverhangResult(
        max_angle_deg=float(max_angle_deg), bands_deg=[float(b) for b in bands],
        band_area_mm2=[float(x) for x in band_area],
        down_area_mm2=float(a[over].sum()), bed_area_mm2=float(a[down & on_bed].sum()),
        steep_area_mm2=float((a * loose)[steep_all].sum()),
        steepest_deg=float(np.nanmax(angle[shown])) if shown.any() else 0.0,
        islands=islands,
        bridge_max_mm=None if bridge_max_mm is None else float(bridge_max_mm),
        bridges=bridges, bridged_area_mm2=float((a * bridged).sum()),
        angle_deg=angle, bridged=bridged, bridge_span_mm=span, island=island)


def _islands(mesh: Mesh, steep: np.ndarray, angle: np.ndarray, loose: np.ndarray,
             hangs: np.ndarray, z_bed: float, resolution: float
             ) -> tuple[list[Island], np.ndarray]:
    island = np.full(len(mesh), -1)
    if not steep.any():
        return [], island
    t, a = mesh.tris, mesh.areas
    verts, faces = weld(mesh)
    nb = neighbours(faces, len(verts))
    label = patches(steep, nb)
    si = np.flatnonzero(steep)
    found = []
    for lab in np.unique(label[si]):
        spot = si[label[si] == lab]
        w = a[spot] * loose[spot]
        cen = t[spot].mean(axis=1)
        mid = (cen * a[spot, None]).sum(axis=0) / max(a[spot].sum(), 1e-30)
        at = cen[np.argmin(np.linalg.norm(cen - mid, axis=1))]
        seg_a, seg_b, held = rim(spot, steep, nb, faces, verts, hangs, bed_z=z_bed)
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
