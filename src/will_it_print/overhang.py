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

What this does NOT know yet: how small an overhang is too small to matter. It reports area
and where; judging is yours.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bridge import Bridge, find_bridges
from .mesh import Mesh


@dataclass(frozen=True)
class OverhangResult:
    max_angle_deg: float          # the profile's limit
    bands_deg: list[float]        # band edges, rising, from vertical
    band_area_mm2: list[float]    # len(bands) + 1 values: <= first edge, ..., > last edge
    down_area_mm2: float          # all down-facing area off the bed
    bed_area_mm2: float           # area resting on the bed (the first layer's footprint)
    steep_area_mm2: float         # steeper than max_angle_deg, bridges taken out
    steepest_deg: float           # steepest down-facing angle off the bed, bridges left out
    steep_zone_z_mm: list[float] = field(default_factory=list)  # heights with steep area
    bridge_max_mm: float | None = None    # None: bridges were not looked for
    bridges: list[Bridge] = field(default_factory=list)   # longest first
    bridged_area_mm2: float = 0.0
    angle_deg: np.ndarray | None = field(default=None, repr=False, compare=False)
    # per triangle: angle from vertical for down-facing triangles off the bed, NaN otherwise
    bridged: np.ndarray | None = field(default=None, repr=False, compare=False)
    # per triangle: share of its area printed as a bridge, 0..1
    bridge_span_mm: np.ndarray | None = field(default=None, repr=False, compare=False)
    # per triangle: longest bridge crossing through it, NaN if none

    @property
    def long_bridges(self) -> list[Bridge]:
        if self.bridge_max_mm is None:
            return []
        return [b for b in self.bridges if b.span_mm > self.bridge_max_mm]

    def to_dict(self) -> dict:
        skip = {"angle_deg", "bridged", "bridge_span_mm", "bridges"}
        d = {k: v for k, v in self.__dict__.items() if k not in skip}
        d["bridges"] = [b.to_dict() for b in self.bridges]
        d["steep_share"] = self.steep_area_mm2 / self.down_area_mm2 if self.down_area_mm2 else 0.0
        return d


def check_overhang(mesh: Mesh, max_angle_deg: float = 45.0, *,
                   bands_deg: tuple[float, ...] | None = None,
                   bed_eps: float = 0.02, bridge_max_mm: float | None = None,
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
    zs = np.round(t[steep][:, :, 2].mean(axis=1), 0) if steep.any() else np.array([])
    return OverhangResult(
        max_angle_deg=float(max_angle_deg), bands_deg=[float(b) for b in bands],
        band_area_mm2=[float(x) for x in band_area],
        down_area_mm2=float(a[over].sum()), bed_area_mm2=float(a[down & on_bed].sum()),
        steep_area_mm2=float((a * loose)[steep_all].sum()),
        steepest_deg=float(np.nanmax(angle[shown])) if shown.any() else 0.0,
        steep_zone_z_mm=sorted({float(z) for z in zs})[:50],
        bridge_max_mm=None if bridge_max_mm is None else float(bridge_max_mm),
        bridges=bridges, bridged_area_mm2=float((a * bridged).sum()),
        angle_deg=angle, bridged=bridged, bridge_span_mm=span)
