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
   Where the ceiling runs into another body (``bodies.py``), that body holds it when it has
   material just below the edge; when its own underside carries on at the same height, the
   two are one ceiling.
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
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .inside import Above
from .mesh import Mesh, neighbours, weld
from .wall import refine_tracked

CEILING_TILT_DEG = 10.0     # a ceiling lies within this of horizontal
ASIDE_MM, BELOW_MM = 0.3, 0.2   # where another body must have material to hold an edge
AXES = 8                    # crossing directions tried, every 180° / AXES
_TIE = 1e-7
_STRIPS = 256               # strips across each direction in the crossing search
_STRIP_PAD = 1e-6           # mm an edge's strip range is widened by, for round-off
_DIRECT = 4_000_000         # points x edges up to which every point tests every edge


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
    # The rim (starts, ends, held) of each ceiling patch that has a held edge, and per input
    # triangle the patch it is in: enough to judge a piece of a triangle on its own.
    rims: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict, repr=False, compare=False)
    patch: np.ndarray | None = field(default=None, repr=False, compare=False)

    def judge(self, tris: np.ndarray, of: np.ndarray, resolution: float
              ) -> tuple[np.ndarray, np.ndarray]:
        """``bridged`` and ``span_mm`` for ``tris``, pieces cut from input triangles ``of``."""
        share, span = np.zeros(len(tris)), np.full(len(tris), np.nan)
        patch = np.full(len(tris), -1) if self.patch is None else self.patch[of]
        for lab in np.unique(patch[patch >= 0]):
            rows = np.flatnonzero(patch == lab)
            share[rows], span[rows] = _judge(tris[rows], self.rims[lab], resolution)[:2]
        return share, span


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
    if mesh.buried is not None:
        down &= ~mesh.buried
    angle = np.degrees(np.arcsin(np.clip(-n[:, 2], 0.0, 1.0)))   # from vertical
    ceiling = down & (angle >= 90.0 - CEILING_TILT_DEG)
    if not ceiling.any():
        return empty
    hangs = down & (angle > max_overhang_deg)       # a neighbour like this holds nothing

    verts, faces = weld(mesh)
    nb = neighbours(faces, verts)

    ci = np.flatnonzero(ceiling)
    rests, joins = across_bodies(mesh, ceiling, nb, hangs)
    joins = np.where((joins >= 0) & ceiling[joins], joins, -1)
    label = patches(ceiling, nb, joins)

    bridged = np.zeros(n_tri)
    span_tri = np.full(n_tri, np.nan)
    found: list[Bridge] = []
    rims, patch_of = {}, np.full(n_tri, -1)
    for lab in np.unique(label[ci]):
        patch = ci[label[ci] == lab]
        seg_a, seg_b, held = rim(patch, ceiling, nb, faces, verts, hangs, rests=rests,
                                 joins=joins)
        if not len(seg_a):
            continue
        seg_a, seg_b = seg_a[:, :2], seg_b[:, :2]
        if not held.any():
            continue
        rims[int(lab)], patch_of[patch] = (seg_a, seg_b, held), lab
        bridged[patch], span_tri[patch], pts, s_area, span = _judge(
            t[patch], rims[int(lab)], resolution)
        ok = np.isfinite(span)
        if not ok.any():
            continue
        # where: of the points with the longest crossing, the one nearest the patch centre
        longest = ok & (span >= span[ok].max() - 1e-6)
        centre = (pts * s_area[:, None]).sum(axis=0) / s_area.sum()
        i = int(np.argmin(np.where(longest, np.linalg.norm(pts - centre, axis=1), np.inf)))
        found.append(Bridge(span_mm=float(span[i]), area_mm2=float(s_area[ok].sum()),
                            loose_mm2=float(s_area[~ok].sum()),
                            at_mm=[float(x) for x in pts[i]]))
    found.sort(key=lambda b: -b.span_mm)
    return BridgeMap(found, bridged, span_tri, rims, patch_of)


def _judge(tris: np.ndarray, rim_: tuple[np.ndarray, np.ndarray, np.ndarray],
           resolution: float) -> tuple[np.ndarray, ...]:
    """Per ceiling triangle the share that is bridged and its longest crossing; then the
    samples that say so: their centres, areas and crossings."""
    small, parent = refine_tracked(tris, resolution)
    pts, area = small.mean(axis=1), Mesh(small).areas
    span = _crossings(pts[:, :2], *rim_)
    ok = np.isfinite(span)
    share = (np.bincount(parent, area * ok, len(tris))
             / np.maximum(np.bincount(parent, area, len(tris)), 1e-30))
    worst = np.full(len(tris), -np.inf)
    np.maximum.at(worst, parent[ok], span[ok])
    return share, np.where(np.isfinite(worst), worst, np.nan), pts, area, span


def across_bodies(mesh: Mesh, member: np.ndarray, nb: np.ndarray, hangs: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """What the edges of the ``member`` triangles meet where they run into another body
    (the triangle across is ``buried``). Per triangle and edge: ``rests``, whether that body
    has material just below the edge and so holds it; ``joins``, else the triangle of
    ``hangs`` that carries on from there, the underside of a body that is itself in the air
    at this height, or -1."""
    rests, joins = np.zeros(nb.shape, dtype=bool), np.full(nb.shape, -1)
    if mesh.buried is None:
        return rests, joins
    i, k = np.nonzero(member[:, None] & (nb >= 0) & mesh.buried[nb])
    if not len(i):
        return rests, joins
    t = mesh.tris[i]
    r = np.arange(len(i))
    a, b, c = t[r, k], t[r, (k + 1) % 3], t[r, (k + 2) % 3]
    side = np.column_stack([(b - a)[:, 1], -(b - a)[:, 0]])          # level, across the edge
    side *= -np.sign(np.einsum("ij,ij->i", side, (c - a)[:, :2]))[:, None]
    side /= np.maximum(np.linalg.norm(side, axis=1), 1e-30)[:, None]
    solid = Above(mesh.tris)
    votes, meets = np.zeros(len(i), dtype=int), np.full(len(i), -1)
    for f in (0.25, 0.75, 0.5):
        p = a + f * (b - a)
        p[:, :2] += ASIDE_MM * side
        votes += solid.winding(p - [0.0, 0.0, BELOW_MM]) >= 1
        which, z = solid.lowest(p - [0.0, 0.0, ASIDE_MM + 0.05])
        ok = (which >= 0) & (np.abs(z - p[:, 2]) <= ASIDE_MM + 0.05)
        ok[ok] = hangs[which[ok]]
        meets = np.where(ok, which, meets)
    joins[i, k] = meets
    rests[i, k] = (votes >= 2) & (meets < 0)
    return rests, joins


def patches(member: np.ndarray, nb: np.ndarray, joins: np.ndarray | None = None) -> np.ndarray:
    """Label per triangle: member triangles that share an edge, or that ``joins`` puts
    together, get the same label."""
    n_tri = len(member)
    mi = np.flatnonzero(member)
    rows, cols = [], []
    for k in range(3):
        u = nb[mi, k]
        ok = u >= 0
        ok[ok] = member[u[ok]]
        rows.append(mi[ok])
        cols.append(u[ok])
        if joins is not None:
            ok = joins[mi, k] >= 0
            rows.append(mi[ok])
            cols.append(joins[mi[ok], k])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_tri, n_tri))
    return connected_components(g, directed=False)[1]


def rim(patch: np.ndarray, member: np.ndarray, nb: np.ndarray, faces: np.ndarray,
        verts: np.ndarray, hangs: np.ndarray, bed_z: float | None = None,
        rests: np.ndarray | None = None, joins: np.ndarray | None = None
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rim edges of a patch, ``(start (m, 3), end (m, 3), held (m,))``. An edge is HELD
    when the triangle across it runs down from it and does not hang itself, or (given
    ``bed_z``) when the edge lies on the bed, or when it ``rests`` on another body. Where the
    patch ``joins`` a triangle of another body it goes on, so there is no rim."""
    z = verts[:, 2]
    seg_a, seg_b, held = [], [], []
    for k in range(3):
        u = nb[patch, k]
        edge = (u < 0) | ~member[np.maximum(u, 0)]
        if joins is not None:
            edge &= joins[patch, k] < 0
        if not edge.any():
            continue
        tt, uu = patch[edge], u[edge]
        v0, v1 = faces[tt, k], faces[tt, (k + 1) % 3]
        edge_low = np.minimum(z[v0], z[v1])
        ok = uu >= 0
        runs_down = np.zeros(len(tt), dtype=bool)
        runs_down[ok] = z[faces[uu[ok]]].min(axis=1) < edge_low[ok] - 1e-4
        ok[ok] = ~hangs[uu[ok]]
        on_bed = (np.zeros(len(tt), dtype=bool) if bed_z is None
                  else np.maximum(z[v0], z[v1]) <= bed_z + 1e-4)
        seg_a.append(verts[v0])
        seg_b.append(verts[v1])
        held.append((ok & runs_down) | on_bed | (False if rests is None else rests[tt, k]))
    if not seg_a:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=bool)
    return np.concatenate(seg_a), np.concatenate(seg_b), np.concatenate(held)


def _crossings(p: np.ndarray, a: np.ndarray, b: np.ndarray, held: np.ndarray) -> np.ndarray:
    """For each 2-D point, the shortest line through it in ``AXES`` directions whose two
    ends both land on held rim segments; ``inf`` when none does."""
    best = np.full(len(p), np.inf)
    if not len(p) or not len(a):
        return best
    for k in range(AXES):
        th = math.pi * k / AXES
        d = np.array([math.cos(th), math.sin(th)])
        if len(p) * len(a) <= _DIRECT:          # small: strips would cost more than they save
            best = np.minimum(best, _crossings_along(p, a, b, held, d))
            continue
        # A line along d through a point meets only the rim edges whose extent across d
        # covers the point. Cut that extent into strips and test each point only against
        # the edges in its own strip: a big ceiling has thousands of points and thousands
        # of rim edges, and testing all of them against all took an hour on one part.
        side = np.array([-d[1], d[0]])
        yp, ya, yb = p @ side, a @ side, b @ side
        lo_e = np.minimum(ya, yb) - _STRIP_PAD
        hi_e = np.maximum(ya, yb) + _STRIP_PAD
        y0 = float(min(yp.min(), lo_e.min()))
        width = max((float(max(yp.max(), hi_e.max())) - y0) / _STRIPS, 1e-6)
        strip_p = np.floor((yp - y0) / width).astype(np.int64)
        first = np.floor((lo_e - y0) / width).astype(np.int64)
        count = np.floor((hi_e - y0) / width).astype(np.int64) - first + 1
        edge_of = np.repeat(np.arange(len(a)), count)
        strip_e = np.repeat(first, count) + (np.arange(len(edge_of))
                                             - np.repeat(np.cumsum(count) - count, count))
        order_e = np.argsort(strip_e, kind="stable")
        strip_e, edge_of = strip_e[order_e], edge_of[order_e]
        order_p = np.argsort(strip_p, kind="stable")
        cuts_p = np.flatnonzero(np.diff(strip_p[order_p])) + 1
        for idx in np.split(order_p, cuts_p):
            s = strip_p[idx[0]]
            i0, i1 = np.searchsorted(strip_e, [s, s + 1])
            if i0 == i1:
                continue
            ei = edge_of[i0:i1]
            best[idx] = np.minimum(best[idx], _crossings_along(p[idx], a[ei], b[ei],
                                                               held[ei], d))
    return best


def _crossings_along(p: np.ndarray, a: np.ndarray, b: np.ndarray, held: np.ndarray,
                     d: np.ndarray) -> np.ndarray:
    """``_crossings`` for one direction ``d``, every point against every edge given."""
    out = np.full(len(p), np.inf)
    e = b - a
    den = d[0] * e[:, 1] - d[1] * e[:, 0]                           # cross(d, e)
    live = np.abs(den) > 1e-12
    chunk = max(1, 2_000_000 // max(1, len(a)))
    for s in range(0, len(p), chunk):
        q = a[None, :, :] - p[s:s + chunk, None, :]                  # (S, E, 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = (q[..., 0] * e[:, 1] - q[..., 1] * e[:, 0]) / den
            uu = (q[..., 0] * d[1] - q[..., 1] * d[0]) / den
        hit = live & (uu >= -1e-9) & (uu <= 1.0 + 1e-9)
        fwd = _nearest(np.where(hit & (tt > 1e-9), tt, np.inf), held)
        back = _nearest(np.where(hit & (tt < -1e-9), -tt, np.inf), held)
        both = np.isfinite(fwd) & np.isfinite(back)
        out[s:s + chunk] = np.where(both, fwd + back, np.inf)
    return out


def _nearest(dist: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Distance to the nearest rim hit per row, or inf when that hit is a free edge (a
    tie between a held and a free edge, at a corner, counts as free)."""
    near = dist.min(axis=1)
    tied = dist <= near[:, None] + _TIE
    all_held = ~(tied & ~held[None, :]).any(axis=1)
    return np.where(np.isfinite(near) & all_held, near, np.inf)
