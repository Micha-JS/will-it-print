"""Thinnest wall: is there anything left for the nozzle to extrude?

A perfectly closed mesh can still fail to print: where the outer skin passes within a
fraction of a millimetre of an inner surface, the wall is thinner than one extrusion line
and the slicer drops it — the print gets a hole the mesh never had.

METHOD. The surface is cut into small triangles (no edge longer than ``resolution``). From
the centre ``p`` of each, with outward normal ``n_p``, find the nearest point ``q`` on
another triangle (normal ``n_q``) such that the two surfaces FACE EACH OTHER ACROSS
MATERIAL:

* ``n_p · n_q <= -cos 30°`` — the faces are within 30° of opposite. At a corner of
  material (a wall meeting a flank at 54°, say) the two faces converge to an edge, and a
  point near its tip sits arbitrarily close to the other face however thick the part is.
  Without this every sharp corner reads as a zero wall. A real taper still counts: its
  faces converge at well under 30°.
* the line ``p -> q`` runs INTO the material from ``p`` (against ``n_p``) and OUT of it at
  ``q`` (along ``n_q``), each within 60°. This is what keeps a hole from reading as a wall:
  across a bore the two sides face each other too, but the line between them runs through
  air, with the normals.

The distance is exact on the mesh (point to triangle, not point to vertex), so a coarse
export is measured as coarse as it is: measure the file you will print.

Where a narrow gap lies beside the wall (a sleeve in a ring, a print-in-place joint), the
nearest facing surfaces are all across the gap. Points that found only such ones look again
from a little way inside the material, deeper each time (``SHIFTS``).

Only walls up to ``max_mm`` are looked for (a thick part costs nothing); a point with no
such partner has no thin wall.

THREE KINDS of thin spot are told apart, because a printer makes them differently:

* **wall** — the surfaces stand (normal within 60° of horizontal): built from extrusion
  LINES side by side, so the limit is a number of line widths.
* **skin** — a floor, roof or ledge (normal within 30° of vertical): built from LAYERS
  stacked, so the limit is a number of layer heights.
* **edge** — within ``edge_pad`` of a sharp edge of the mesh (faces meeting at more than
  30°), or anywhere the two facing surfaces open up by more than ``TAPER_DEG``: the tip of
  a taper or chamfer, a knife edge. Every chamfer runs out to zero there,
  so it is reported but never failed: the slicer simply leaves off what is narrower than a
  line. Except where two parallel faces stand closer than the narrowest line (``min_line``):
  a pin or a low rib that thin is all edge, and nothing of it gets printed. That is a wall.

It grew out of a slice-by-slice method that only worked for parts whose horizontal sections
are star-shaped (vessels); the facing rules are the same, the search is now fully 3-D.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .mesh import Mesh, weld

FACE_OPPOSITION = 0.866     # cos 30°
THROUGH = 0.5               # cos 60°
# Two facing surfaces that open up by more than this are a TAPER (a chamfer, a knife lip),
# not a wall: its thin end is unavoidable and prints down to one line. A real thin wall has
# nearly parallel faces. Measured on a pot (2026-11-20): a mouth lip and a foot chamfer,
# both ~23°, read 0.3 mm 0.5-1 mm from their tips — past any fixed distance from the edge.
TAPER_DEG = 15.0
COS_TAPER = math.cos(math.radians(TAPER_DEG))
# A wall drawn exactly at a limit must meet it. A round wall in an STL is a polygon, so
# its measured thickness comes out a hair under the drawn one: the 1.32 mm test cup
# (3 lines) measured 1.318 and was warned as "1.32 mm, under the 1.32 mm" (2026-11-21).
# A thickness this close under a limit counts as meeting it. 0.01 mm is far under what
# a 0.4 mm nozzle can resolve, so no wall that really is too thin slips through.
LIMIT_TOL_MM = 0.01


KINDS = ("wall", "skin", "edge")
PARALLEL_DEG = 5.0      # faces within this of parallel are no tip
# A thin spot smaller than this (mm² of surface) is only mentioned: about one line width by
# one mm. Such a speck is where a groove runs out against a wall or a tip that slipped past
# the edge rule (0.21 mm over 0.1 mm² on a real pot); the slicer leaves it off or fills it.
SPECK_MM2 = 0.5
SHIFTS = (0.05, 0.1, 0.2, 0.4, 0.8)     # x max_mm: how far inside to look from


@dataclass(frozen=True)
class WallResult:
    min_mm: dict[str, float | None]       # thinnest per kind; None: nothing under max_mm
    at_mm: dict[str, list[float] | None]  # where (midpoint across the thinnest spot)
    thin_area_mm2: dict[str, dict[str, float]]   # kind -> {limit name: area under it}
    max_mm: float                         # the search limit
    resolution_mm: float
    edge_pad_mm: float
    samples: int = 0
    area_mm2: dict[str, float] = field(default_factory=dict)   # kind -> all its surface
    thickness: np.ndarray | None = field(default=None, repr=False, compare=False)
    kind: np.ndarray | None = field(default=None, repr=False, compare=False)
    sample_tris: np.ndarray | None = field(default=None, repr=False, compare=False)
    # per sample: the index of the mesh triangle it was cut from
    sample_parent: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def min_wall_mm(self) -> float | None:
        return self.min_mm["wall"]

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()
                if k not in ("thickness", "kind", "sample_tris", "sample_parent")}


def refine(tris: np.ndarray, max_edge: float) -> np.ndarray:
    """Split triangles until no edge exceeds ``max_edge``. The surface and the winding are
    unchanged."""
    return refine_tracked(tris, max_edge)[0]


def refine_tracked(tris: np.ndarray, max_edge: float) -> tuple[np.ndarray, np.ndarray]:
    """``refine``, plus for every small triangle the index of the input triangle it came
    from.

    A triangle is halved at its longest edge, except where it is narrow. Halving a needle (a
    round wall in an STL is made of them, as long as the part is high) leaves a needle AND a
    flat triangle just as long, so the pieces triple with every halving: a sleeve of 2016
    triangles became 1.1 million (2026-12-27). A needle is cut across into strips instead,
    and a flat triangle at the foot of its height, which makes two needles."""
    done, parents = [], []
    cur, par = tris, np.arange(len(tris))
    narrow = 0.5 * max_edge
    while len(cur):
        e = np.linalg.norm(cur[:, [1, 2, 0]] - cur, axis=2)      # edge i runs from i to i+1
        longest = e.max(axis=1)
        fits = longest <= max_edge
        needle = ~fits & (e.min(axis=1) <= narrow)
        rest = ~fits & ~needle
        done.append(cur[fits])
        parents.append(par[fits])
        if needle.any():
            strips, of = _cut_needles(cur[needle], e[needle], max_edge)
            done.append(strips)
            parents.append(par[needle][of])
        cur, par, e, longest = cur[rest], par[rest], e[rest], longest[rest]
        if not len(cur):
            break
        r = _rolled(cur, e.argmax(axis=1))                       # longest edge is r0-r1
        along = _dot(r[:, 2] - r[:, 0], r[:, 1] - r[:, 0]) / longest ** 2
        height = np.linalg.norm(r[:, 2] - r[:, 0] - along[:, None] * (r[:, 1] - r[:, 0]), axis=1)
        at = np.where(height <= narrow, along, 0.5)[:, None]
        m = r[:, 0] + at * (r[:, 1] - r[:, 0])
        cur = np.concatenate([np.stack([r[:, 0], m, r[:, 2]], axis=1),
                              np.stack([m, r[:, 1], r[:, 2]], axis=1)])
        par = np.concatenate([par, par])
    if not done:
        return tris[:0], np.zeros(0, dtype=int)
    return np.concatenate(done), np.concatenate(parents)


def _rolled(tris: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Each triangle with corner ``first[i]`` in front, same winding."""
    order = np.stack([first, (first + 1) % 3, (first + 2) % 3], axis=1)
    return np.take_along_axis(tris, order[:, :, None], axis=1)


def _cut_needles(tris: np.ndarray, e: np.ndarray,
                 max_edge: float) -> tuple[np.ndarray, np.ndarray]:
    """Cut triangles with one short edge (at most half of ``max_edge``) across, parallel to
    that edge: a tip and strips of two triangles each. Returns them and, for each, the index
    of its needle."""
    r = _rolled(tris, e.argmin(axis=1))                          # short edge b-c, tip a
    b, c, a = r[:, 0], r[:, 1], r[:, 2]
    # a strip's diagonal is at most its length plus its width
    n = np.ceil(e.max(axis=1) / (max_edge - e.min(axis=1))).astype(int)
    of = np.repeat(np.arange(len(tris)), n)
    i = np.arange(len(of)) - np.repeat(np.cumsum(n) - n, n)      # 0 .. n-1 from the tip
    lo, hi = (i / n[of])[:, None], ((i + 1) / n[of])[:, None]
    a, ab, ac = a[of], (b - a)[of], (c - a)[of]
    b0, c0, b1, c1 = a + lo * ab, a + lo * ac, a + hi * ab, a + hi * ac
    strip = i > 0
    return (np.concatenate([np.stack([b0, b1, c1], axis=1),
                            np.stack([b0, c1, c0], axis=1)[strip]]),
            np.concatenate([of, of[strip]]))


def _dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", u, v)


def closest_points(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest point to each ``p[i]`` on triangle ``(a[i], b[i], c[i])`` (Ericson,
    Real-Time Collision Detection, 5.1.5), vectorised. Triangles must not be degenerate."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    out = np.empty_like(p)
    todo = np.ones(len(p), dtype=bool)

    def take(mask: np.ndarray, value: np.ndarray) -> None:
        m = mask & todo
        out[m] = value[m]
        todo[m] = False

    with np.errstate(divide="ignore", invalid="ignore"):
        take((d1 <= 0) & (d2 <= 0), a)
        take((d3 >= 0) & (d4 <= d3), b)
        take((d6 >= 0) & (d5 <= d6), c)
        take((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / (d1 - d3))[:, None] * ab)
        take((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / (d2 - d6))[:, None] * ac)
        take((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
             b + ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None] * (c - b))
        s = va + vb + vc
        take(todo.copy(), a + (vb / s)[:, None] * ab + (vc / s)[:, None] * ac)
    return out


def check_wall(mesh: Mesh, limits: dict[str, dict[str, float]] | None = None, *,
               max_mm: float = 3.0, resolution: float = 1.0, edge_pad: float = 0.45,
               neighbours: int = 12, chunk: int = 50000, min_line: float = 0.0) -> WallResult:
    """Thinnest wall, skin and edge of ``mesh``. ``limits`` gives, per kind, named
    thresholds ({"wall": {"min": 1.2}, "skin": {"min": 0.6}}) for which the area thinner
    than that is reported. Parallel faces closer than ``min_line`` are a wall even beside
    an edge."""
    limits = limits or {}
    src = np.flatnonzero(mesh.areas > 1e-12)
    t, parent = refine_tracked(mesh.tris[src], resolution)
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    keep = area > 1e-12
    t, cr, area, parent = t[keep], cr[keep], area[keep], src[parent[keep]]
    n = cr / (2.0 * area[:, None])
    p = t.mean(axis=1)
    if mesh.buried is not None:         # surfaces inside another body are not there in print
        keep = ~mesh.buried[parent]
        t, area, parent, n, p = t[keep], area[keep], parent[keep], n[keep], p[keep]
    # Candidates come from ONE search in 6-D, position plus the normal scaled by s: each
    # triangle is stored as (q, s·n_q) and looked up as (p, -s·n_p). Its distance squared is
    # |p - q|² + s²·|n_q + n_p|². A real partner is within ``reach`` and faces within 30° of
    # opposite, so |n_q + n_p|² <= 2 - 2·cos 30°; a neighbour on the SAME surface has
    # |n_q + n_p| near 2 and, with s = 2·reach, falls far outside the radius. The search
    # therefore never returns the thousands of same-side neighbours a plain 3-D ball would.
    # Of the opposite side only the ``neighbours`` nearest are measured exactly: every
    # triangle is at most ``resolution`` across, so the one holding the true foot point is
    # among the first few centres around it.
    reach = max_mm + resolution      # a triangle's points lie within its longest edge of p
    s = 2.0 * reach
    radius = math.sqrt(reach ** 2 + s ** 2 * (2.0 - 2.0 * FACE_OPPOSITION))
    # Plain midpoint splits: on flat faces and round walls thousands of points share a
    # coordinate, and scipy's default (balanced, compact) tree answers up to 4x slower there.
    tree = cKDTree(np.hstack([p, s * n]), balanced_tree=False, compact_nodes=False)
    thick = np.full(len(p), np.inf)
    foot = np.zeros_like(p)
    foot_n = np.zeros_like(p)
    foot_j = np.full(len(p), -1)
    for i0 in range(0, len(p), chunk):
        idx = np.arange(i0, min(i0 + chunk, len(p)))
        for shift in (0.0, *SHIFTS):
            dist, nb = tree.query(np.hstack([p[idx] - shift * max_mm * n[idx], -s * n[idx]]),
                                  k=neighbours, distance_upper_bound=radius, workers=-1)
            hit = np.isfinite(dist)
            pi = np.broadcast_to(idx[:, None], nb.shape)[hit]
            qj = nb[hit].astype(np.int64)
            ok = _dot(n[pi], n[qj]) <= -FACE_OPPOSITION
            pi, qj = pi[ok], qj[ok]
            q = closest_points(p[pi], t[qj, 0], t[qj, 1], t[qj, 2])
            g = q - p[pi]
            d = np.linalg.norm(g, axis=1)
            ok = ((-_dot(g, n[pi]) > THROUGH * d) & (_dot(g, n[qj]) > THROUGH * d)
                  & (d <= max_mm))
            pi, d, q, qj = pi[ok], d[ok], q[ok], qj[ok]
            order = np.lexsort((d, pi))                     # nearest partner per point first
            pi, d, q, qj = pi[order], d[order], q[order], qj[order]
            first = np.ones(len(pi), dtype=bool)
            first[1:] = pi[1:] != pi[:-1]
            sel = pi[first]
            thick[sel], foot[sel], foot_n[sel] = d[first], q[first], n[qj[first]]
            foot_j[sel] = qj[first]
            # only a list that is full can have left the true partner out
            idx = idx[~np.isfinite(thick[idx]) & hit[:, -1]]
            if shift == 0.0 and len(idx):
                # Is there any at all? Seen from max_mm / 2 inside, the far side of a wall
                # up to max_mm thick is nearer than anything across a gap. One look at the
                # nearest few says no for most.
                half = 0.5 * max_mm
                _, nb = tree.query(np.hstack([p[idx] - half * n[idx], -s * n[idx]]), k=4,
                                   distance_upper_bound=math.sqrt(
                                       (half + 0.7 * resolution) ** 2
                                       + s ** 2 * (2.0 - 2.0 * COS_TAPER)), workers=-1)
                behind = np.zeros(len(idx), dtype=bool)
                for col in nb.T:
                    k = np.flatnonzero(col < len(p))
                    g = p[col[k]] - p[idx[k]]
                    # no point of a triangle is nearer than its plane
                    behind[k] |= ((_dot(g, n[idx[k]]) < 0)
                                  & (_dot(g, n[col[k]]) <= max_mm + LIMIT_TOL_MM))
                idx = idx[behind]
            if not len(idx):
                break
    thick[~np.isfinite(thick)] = np.nan
    kind = np.where(np.abs(n[:, 2]) >= FACE_OPPOSITION, 1, 0)
    thin = np.flatnonzero(np.isfinite(thick))
    if len(thin):
        near = _sharp_edge_distance(mesh, p[thin], edge_pad) < edge_pad
        facing = _dot(n[thin], foot_n[thin])
        taper = facing > -COS_TAPER
        gone = (near & (kind[thin] == 0) & (thick[thin] < min_line - LIMIT_TOL_MM)
                & (facing <= -math.cos(math.radians(PARALLEL_DEG))))
        gone = np.flatnonzero(gone)
        if len(gone):
            rows = thin[gone]
            spot = _spots(mesh, p[rows], parent[rows], rows, foot_j[rows], 1.5 * resolution)
            near[gone[np.bincount(spot, area[rows])[spot] >= SPECK_MM2]] = False
        kind[thin[near | taper]] = 2
    mins, ats, areas, totals = {}, {}, {}, {}
    for k, name in enumerate(KINDS):
        sel = np.flatnonzero((kind == k) & np.isfinite(thick))
        if len(sel):
            j = sel[np.argmin(thick[sel])]
            mins[name] = float(thick[j])
            ats[name] = [float(x) for x in 0.5 * (p[j] + foot[j])]
        else:
            mins[name], ats[name] = None, None
        tk = np.nan_to_num(thick, nan=np.inf)
        areas[name] = {lim_name: float(area[(kind == k) & (tk < lim - LIMIT_TOL_MM)].sum())
                       for lim_name, lim in limits.get(name, {}).items()}
        totals[name] = float(area[kind == k].sum())
    return WallResult(min_mm=mins, at_mm=ats, thin_area_mm2=areas, max_mm=max_mm,
                      resolution_mm=resolution, edge_pad_mm=edge_pad, samples=len(p),
                      area_mm2=totals, thickness=thick, kind=kind, sample_tris=t,
                      sample_parent=parent)


def _spots(mesh: Mesh, p: np.ndarray, parent: np.ndarray, rows: np.ndarray, foot: np.ndarray,
           reach: float) -> np.ndarray:
    """Which of the samples ``rows`` (at ``p``, cut from the mesh triangles ``parent``) make up
    one spot: they lie within ``reach`` on the same triangle or on two that touch, or
    opposite each other (``foot``: the sample across the wall)."""
    _, faces = weld(mesh)
    _, nb = cKDTree(p).query(p, k=9, distance_upper_bound=reach, workers=-1)
    i, k = np.nonzero(nb < len(p))
    j = nb[i, k]
    fi, fj = faces[parent[i]], faces[parent[j]]
    ok = (parent[i] == parent[j]) | (fi[:, :, None] == fj[:, None, :]).any(axis=(1, 2))
    at = np.minimum(np.searchsorted(rows, foot), len(rows) - 1)
    across = np.flatnonzero(rows[at] == foot)
    i, j = np.concatenate([i[ok], across]), np.concatenate([j[ok], at[across]])
    g = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(p), len(p)))
    return connected_components(g, directed=False)[1]


def sharp_edges(mesh: Mesh, angle_deg: float = 30.0) -> np.ndarray:
    """Mesh edges where the two faces meet at more than ``angle_deg``, as (m, 2, 3)."""
    verts, faces = weld(mesh)
    nrm = mesh.normals
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    f = np.tile(np.arange(len(faces)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, f = key[order], f[order]
    pair = np.flatnonzero((key[1:] == key[:-1]).all(axis=1))
    # (an edge with three or more faces pairs up more than once; it is sharp anyway)
    dots = _dot(nrm[f[pair]], nrm[f[pair + 1]])
    sharp = key[pair][dots < math.cos(math.radians(angle_deg))]
    return verts[sharp]


def _sharp_edge_distance(mesh: Mesh, pts: np.ndarray, pad: float) -> np.ndarray:
    """Distance from each point to the nearest sharp edge (inf beyond ``pad``)."""
    seg = sharp_edges(mesh)
    if not len(seg):
        return np.full(len(pts), np.inf)
    step = pad / 4.0
    ln = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    k = np.maximum(1, np.ceil(ln / step).astype(int))
    rep = np.repeat(np.arange(len(seg)), k + 1)
    frac = np.concatenate([np.linspace(0.0, 1.0, kk + 1) for kk in k])
    samples = seg[rep, 0] + frac[:, None] * (seg[rep, 1] - seg[rep, 0])
    d, _ = cKDTree(samples).query(pts, distance_upper_bound=2.0 * pad, workers=-1)
    return np.maximum(d - step / 2.0, 0.0)
