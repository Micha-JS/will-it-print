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

What this does NOT know yet: whether a steep patch is a bridge (held at both ends) or how
small an overhang is too small to matter. It reports area and where; judging is yours.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mesh import Mesh


@dataclass(frozen=True)
class OverhangResult:
    max_angle_deg: float          # the profile's limit
    bands_deg: list[float]        # band edges, rising, from vertical
    band_area_mm2: list[float]    # len(bands) + 1 values: <= first edge, ..., > last edge
    down_area_mm2: float          # all down-facing area off the bed
    bed_area_mm2: float           # area resting on the bed (the first layer's footprint)
    steep_area_mm2: float         # down-facing area steeper than max_angle_deg
    steepest_deg: float           # steepest down-facing angle off the bed (0 if none)
    steep_zone_z_mm: list[float] = field(default_factory=list)  # heights with steep area
    angle_deg: np.ndarray | None = field(default=None, repr=False, compare=False)
    # per triangle: angle from vertical for down-facing triangles off the bed, NaN otherwise

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "angle_deg"}
        d["steep_share"] = self.steep_area_mm2 / self.down_area_mm2 if self.down_area_mm2 else 0.0
        return d


def check_overhang(mesh: Mesh, max_angle_deg: float = 45.0, *,
                   bands_deg: tuple[float, ...] | None = None,
                   bed_eps: float = 0.02) -> OverhangResult:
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
    steep = over & (angle > max_angle_deg)
    zs = np.round(t[steep][:, :, 2].mean(axis=1), 0) if steep.any() else np.array([])
    return OverhangResult(
        max_angle_deg=float(max_angle_deg), bands_deg=[float(b) for b in bands],
        band_area_mm2=[float(x) for x in band_area],
        down_area_mm2=float(a[over].sum()), bed_area_mm2=float(a[down & on_bed].sum()),
        steep_area_mm2=float(a[steep].sum()),
        steepest_deg=float(np.nanmax(angle)) if over.any() else 0.0,
        steep_zone_z_mm=sorted({float(z) for z in zs})[:50], angle_deg=angle)
