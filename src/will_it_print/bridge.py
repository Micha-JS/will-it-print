"""Bridges: a flat ceiling held at both ends prints without support.

A slicer lays the first layer of a flat ceiling as straight lines in the air, from one
wall to the opposite one. That works when the lines are anchored at BOTH ends and are not
too long: PETG sags past a few centimetres. A ceiling held on one side only (a ledge, the
underside of a T) has nothing to anchor the far end to: that stays an overhang.

METHOD.

1. **Ceilings** are the down-facing triangles off the bed lying within ``CEILING_TILT_DEG``
   of horizontal. Neighbouring ceiling triangles (sharing an edge) form one patch.
2. **Each rim edge of a patch is held or free.** Across the edge lies one other triangle.
   When that triangle runs DOWN from the edge, there is material under the edge, built
   before the ceiling layer: the edge is HELD (a tunnel wall, a pillar, the inner wall of
   a void). When it runs up, the edge is a free end (the outer face of a ledge). A
   neighbour that runs down but is itself a steep overhang does not hold: it hangs too.
3. **Every point of the patch looks for a crossing.** From small samples of the patch
   (no edge longer than ``resolution``), lines run in ``AXES`` directions to the rim on
   both sides. When both ends land on held edges, the point can be bridged along that
   line, and the crossing's length is the bridge there. The shortest held crossing counts
   (the slicer picks a good direction too). A point with no held crossing is NOT a bridge:
   it stays in the overhang.
4. **The span of a patch** is its longest such crossing; it is judged against the
   profile's ``bridge_max_mm``.

What this does not know: whether the walls the bridge rests on are themselves printable,
and whether a void under a bridge matters (a bridge's underside is rough). Horizontal
round holes are not bridges here: their top is a curve, with no held edges.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import Mesh, weld
from .wall import refine_tracked

CEILING_TILT_DEG = 10.0     # a ceiling lies within this of horizontal
AXES = 8                    # crossing directions tried, every 180° / AXES
_TIE = 1e-7


@dataclass(frozen=True)
class Bridge:
    span_mm: float          # the longest held crossing in this ceiling
    area_mm2: float         # ceiling area held on two sides (printed as a bridge)
    loose_mm2: float        # ceiling area of the same patch held on one side or none
    at_mm: list[float]      # a point on the longest crossing, near the patch centre

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BridgeMap:
    bridges: list[Bridge]   # one per ceiling patch with any bridged area, longest first
    bridged: np.ndarray     # per input triangle: share of its area that is bridged, 0..1
    span_mm: np.ndarray     # per input triangle: longest crossing through it, NaN if none


def find_bridges(mesh: Mesh, *, max_overhang_deg: float = 45.0, bed_eps: float = 0.02,
                 resolution: float = 1.0) -> BridgeMap:
    n_tri = len(mesh)
    empty = BridgeMap([], np.zeros(n_tri), np.full(n_tri, np.nan))
    if not n_tri:
        return empty
    t, n, a = mesh.tris, mesh.normals, mesh.areas
    z_bed = float(t[:, :, 2].min())
    on_bed = t[:, :, 2].max(axis=1) <= z_bed + bed_eps
    down = (n[:, 2] < 0) & (a > 0) & ~on_bed
    angle = np.degrees(np.arcsin(np.clip(-n[:, 2], 0.0, 1.0)))   # from vertical
    ceiling = down & (angle >= 90.0 - CEILING_TILT_DEG)
    if not ceiling.any():
        return empty
    hangs = down & (angle > max_overhang_deg)       # a neighbour like this holds nothing

    verts, faces = weld(mesh)
    nb = _neighbours(faces, len(verts))
    z = verts[:, 2]

    # patches: ceiling triangles joined across shared edges
    ci = np.flatnonzero(ceiling)
    rows, cols = [], []
    for k in range(3):
        u = nb[ci, k]
        ok = u >= 0
        ok[ok] = ceiling[u[ok]]
        rows.append(ci[ok])
        cols.append(u[ok])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_tri, n_tri))
    _, label = connected_components(g, directed=False)

    bridged = np.zeros(n_tri)
    span_tri = np.full(n_tri, np.nan)
    found: list[Bridge] = []
    for lab in np.unique(label[ci]):
        patch = ci[label[ci] == lab]
        seg_a, seg_b, held = [], [], []
        for k in range(3):
            u = nb[patch, k]
            rim = (u < 0) | ~ceiling[np.maximum(u, 0)]
            if not rim.any():
                continue
            tt, uu = patch[rim], u[rim]
            v0, v1 = faces[tt, k], faces[tt, (k + 1) % 3]
            edge_low = np.minimum(z[v0], z[v1])
            ok = uu >= 0
            runs_down = np.zeros(len(tt), dtype=bool)
            runs_down[ok] = z[faces[uu[ok]]].min(axis=1) < edge_low[ok] - 1e-4
            ok[ok] = ~hangs[uu[ok]]
            seg_a.append(verts[v0, :2])
            seg_b.append(verts[v1, :2])
            held.append(ok & runs_down)
        if not seg_a:
            continue
        seg_a, seg_b, held = np.concatenate(seg_a), np.concatenate(seg_b), np.concatenate(held)
        if not held.any():
            continue
        small, parent = refine_tracked(t[patch], resolution)
        pts = small.mean(axis=1)
        s_area = Mesh(small).areas
        span = _crossings(pts[:, :2], seg_a, seg_b, held)
        ok = np.isfinite(span)
        if not ok.any():
            continue
        tri_ok = np.bincount(parent, weights=s_area * ok, minlength=len(patch))
        bridged[patch] = tri_ok / np.maximum(a[patch], 1e-30)
        worst = np.full(len(patch), -np.inf)
        np.maximum.at(worst, parent[ok], span[ok])
        span_tri[patch] = np.where(np.isfinite(worst), worst, np.nan)
        # where: of the points with the longest crossing, the one nearest the patch centre
        longest = ok & (span >= span[ok].max() - 1e-6)
        centre = (pts * s_area[:, None]).sum(axis=0) / s_area.sum()
        i = int(np.argmin(np.where(longest, np.linalg.norm(pts - centre, axis=1), np.inf)))
        found.append(Bridge(span_mm=float(span[i]), area_mm2=float(s_area[ok].sum()),
                            loose_mm2=float(s_area[~ok].sum()),
                            at_mm=[float(x) for x in pts[i]]))
    found.sort(key=lambda b: -b.span_mm)
    return BridgeMap(found, np.clip(bridged, 0.0, 1.0), span_tri)


def _neighbours(faces: np.ndarray, n_vert: int) -> np.ndarray:
    """``nb[i, k]``: the triangle across edge k (corner k to k+1) of triangle i, or -1
    when that edge is open or shared by more than two triangles."""
    m = len(faces)
    v0 = faces.ravel()                                   # row i*3+k: corner k of tri i
    v1 = faces[:, [1, 2, 0]].ravel()
    key = np.minimum(v0, v1).astype(np.int64) * n_vert + np.maximum(v0, v1)
    _, inv, count = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(count)[:-1]])
    pair = starts[count == 2]
    r1, r2 = order[pair], order[pair + 1]
    other = np.full(3 * m, -1)
    other[r1], other[r2] = r2 // 3, r1 // 3
    nb = other.reshape(m, 3)
    same = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) \
        | (faces[:, 2] == faces[:, 0])
    nb[same] = -1
    return nb


def _crossings(p: np.ndarray, a: np.ndarray, b: np.ndarray, held: np.ndarray) -> np.ndarray:
    """For each 2-D point, the shortest line through it in ``AXES`` directions whose two
    ends both land on held rim segments; ``inf`` when none does."""
    best = np.full(len(p), np.inf)
    e = b - a
    chunk = max(1, 2_000_000 // max(1, len(a)))
    for k in range(AXES):
        th = math.pi * k / AXES
        d = np.array([math.cos(th), math.sin(th)])
        den = d[0] * e[:, 1] - d[1] * e[:, 0]                       # cross(d, e)
        live = np.abs(den) > 1e-12
        for s in range(0, len(p), chunk):
            q = a[None, :, :] - p[s:s + chunk, None, :]              # (S, E, 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = (q[..., 0] * e[:, 1] - q[..., 1] * e[:, 0]) / den
                uu = (q[..., 0] * d[1] - q[..., 1] * d[0]) / den
            hit = live & (uu >= -1e-9) & (uu <= 1.0 + 1e-9)
            fwd = _nearest(np.where(hit & (tt > 1e-9), tt, np.inf), held)
            back = _nearest(np.where(hit & (tt < -1e-9), -tt, np.inf), held)
            both = np.isfinite(fwd) & np.isfinite(back)
            length = np.where(both, fwd + back, np.inf)
            best[s:s + chunk] = np.minimum(best[s:s + chunk], length)
    return best


def _nearest(dist: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Distance to the nearest rim hit per row, or inf when that hit is a free edge (a
    tie between a held and a free edge, at a corner, counts as free)."""
    near = dist.min(axis=1)
    tied = dist <= near[:, None] + _TIE
    all_held = ~(tied & ~held[None, :]).any(axis=1)
    return np.where(np.isfinite(near) & all_held, near, np.inf)
