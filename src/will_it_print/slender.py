"""Slender parts: pillars and fins that stand too tall for how thin they are, and plates
that span too far for how thin they are.

METHOD, pillars and fins. The part is cut into horizontal sections every ``step`` mm. Each
section falls into islands (one outline with its holes). An island's stiffness against
bending is its smallest second moment of area; from it comes an EQUIVALENT THICKNESS, the
thickness of a flat strip just as stiff (``sqrt(12) * radius of gyration``): a fin's own
thickness, 0.87 × the diameter of a round pin, and something close to the diameter of a
tube or a pot, which is why a pot wall is never slender however thin it is.

An island is followed up from section to section while it continues one to one (its
outline overlaps exactly one island below, and that one only it). Its FREE HEIGHT is how
far it has risen since it came off something stiffer: the bed, a merge, a split, or a
section below it at least ``NARROWING`` times stiffer (a pin on a block starts at the
block's top). Its SLENDERNESS is taken at the section where it is worst: the height still
standing above that section over the section's equivalent thickness. A cone, thin only where
nothing is left to stand on it, is not slender; a spire on a wide foot is. A profile limit
(``slender_ratio``, 10 by default: a proposal, not a measured value) turns it into a
warning: such a part wobbles under the nozzle while printing, and under load it buckles.

METHOD, plates. From the wall check's floor-and-roof samples: the downward-facing ones off
the bed, grouped into plates by touch. A plate's span is the diameter of a disc of its
area; span over its median thickness against ``sag_ratio`` (a proposal) says whether it
sags under a load. Only asked when the part carries a load (``--use load``).

What this does not know: what braces a part sideways (a fin tied to a wall at its top is
counted free), the material's stiffness, and the actual load.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree

from .mesh import Mesh, weld

MAX_SECTIONS = 2000     # sections, at most: very tall parts are cut further apart
NARROWING = 1.4         # an island this many times stiffer below counts as a support


@dataclass(frozen=True)
class Column:
    height_mm: float        # free height above its weakest section
    thickness_mm: float     # equivalent thickness of that section
    ratio: float
    at_mm: list[float]      # its top, at the island's centre

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Plate:
    span_mm: float
    thickness_mm: float
    ratio: float
    at_mm: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


def section_islands(verts: np.ndarray, faces: np.ndarray, z: float) -> list[dict]:
    """The islands of the section at height ``z``: per island ``area``, ``centre`` (x, y),
    ``bbox`` (x0, y0, x1, y1) and ``thickness`` (equivalent, mm)."""
    t = verts[faces]                                  # (n, 3, 3)
    above = t[:, :, 2] > z
    cut = np.flatnonzero(above.any(axis=1) & ~above.all(axis=1))
    if not len(cut):
        return []
    tc, fc, ab = t[cut], faces[cut], above[cut]
    n = np.cross(tc[:, 1] - tc[:, 0], tc[:, 2] - tc[:, 0])
    m = len(cut)
    pts = np.zeros((m, 3, 2))
    key = np.zeros((m, 3), dtype=np.int64)
    crosses = np.zeros((m, 3), bool)
    n_vert = int(faces.max()) + 1
    for k in range(3):
        a, b = k, (k + 1) % 3
        crosses[:, k] = ab[:, a] != ab[:, b]
        za, zb = tc[:, a, 2], tc[:, b, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(crosses[:, k], (z - za) / (zb - za), 0.0)
        pts[:, k] = tc[:, a, :2] + s[:, None] * (tc[:, b, :2] - tc[:, a, :2])
        key[:, k] = (np.minimum(fc[:, a], fc[:, b]) * n_vert
                     + np.maximum(fc[:, a], fc[:, b]))        # the mesh edge it lies on
    # each cut triangle crosses exactly two of its edges: its segment runs between them
    ok = crosses.sum(axis=1) == 2
    order = np.argsort(~crosses[ok], axis=1, kind="stable")[:, :2]
    rows = np.flatnonzero(ok)
    p0, p1 = pts[rows, order[:, 0]], pts[rows, order[:, 1]]
    k0, k1 = key[rows, order[:, 0]], key[rows, order[:, 1]]
    # material on the left of the segment, seen from above: it runs along z × normal
    flip = ((p1 - p0) * np.c_[-n[rows, 1], n[rows, 0]]).sum(axis=1) < 0
    p0, p1 = np.where(flip[:, None], p1, p0), np.where(flip[:, None], p0, p1)
    k0, k1 = np.where(flip, k1, k0), np.where(flip, k0, k1)
    nxt = dict(zip(k0.tolist(), range(len(k0))))
    follow = [nxt.get(k) for k in k1.tolist()]
    used = np.zeros(len(k0), bool)
    loops = []
    for s0 in range(len(k0)):
        if used[s0]:
            continue
        loop, s = [], s0
        while s is not None and not used[s]:
            used[s] = True
            loop.append(s)
            s = follow[s]
        if s == s0 and len(loop) >= 3:                  # closed
            loops.append(p0[loop])
    return _islands(loops)


def _moments(p: np.ndarray) -> np.ndarray:
    """Signed area, first and second moments of a closed loop: (A, Sx, Sy, Ixx, Iyy, Ixy)
    with Sx = ∫x, Ixx = ∫y², Iyy = ∫x², Ixy = ∫xy."""
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    return np.array([c.sum() / 2, ((x + x1) * c).sum() / 6, ((y + y1) * c).sum() / 6,
                     ((y * y + y * y1 + y1 * y1) * c).sum() / 12,
                     ((x * x + x * x1 + x1 * x1) * c).sum() / 12,
                     ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * c).sum() / 24])


def _inside(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = ((y > pt[1]) != (y1 > pt[1])) & (
            pt[0] < (x1 - x) * (pt[1] - y) / (y1 - y) + x)
    return bool(hit.sum() % 2)


def _islands(loops: list[np.ndarray]) -> list[dict]:
    mom = [_moments(p) for p in loops]
    outer = [k for k, m in enumerate(mom) if m[0] > 0]
    holes = [k for k, m in enumerate(mom) if m[0] < 0]
    total = {k: mom[k].copy() for k in outer}
    lo = np.array([loops[k].min(axis=0) for k in outer]).reshape(-1, 2)
    hi = np.array([loops[k].max(axis=0) for k in outer]).reshape(-1, 2)
    for h in holes:
        pt = loops[h][0]
        near = np.flatnonzero(((lo <= pt) & (pt <= hi)).all(axis=1))
        homes = [outer[i] for i in near if _inside(pt, loops[outer[i]])]
        if homes:
            total[min(homes, key=lambda k: mom[k][0])] += mom[h]
    out = []
    for k, m in total.items():
        a, sx, sy, ixx, iyy, ixy = m
        if a <= 1e-9:
            continue
        cx, cy = sx / a, sy / a
        ixx_c, iyy_c, ixy_c = ixx - a * cy * cy, iyy - a * cx * cx, ixy - a * cx * cy
        i_min = (ixx_c + iyy_c) / 2 - math.hypot((ixx_c - iyy_c) / 2, ixy_c)
        lo, hi = loops[k].min(axis=0), loops[k].max(axis=0)
        out.append({"area": a, "centre": (cx, cy), "bbox": (*lo, *hi),
                    "thickness": math.sqrt(12 * max(i_min, 0.0) / a)})
    return out


def _overlaps(a: list[dict], b: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of islands ``(i in a, j in b)`` whose boxes overlap."""
    if not a or not b:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    p, q = np.array([i["bbox"] for i in a]), np.array([i["bbox"] for i in b])
    rows, cols = [], []
    step = max(1, 4_000_000 // len(q))
    for s in range(0, len(p), step):
        x = p[s:s + step, None, :]
        i, j = np.nonzero((x[..., 0] <= q[:, 2]) & (q[:, 0] <= x[..., 2])
                          & (x[..., 1] <= q[:, 3]) & (q[:, 1] <= x[..., 3]))
        rows.append(i + s)
        cols.append(j)
    return np.concatenate(rows), np.concatenate(cols)


def find_columns(mesh: Mesh, *, step: float = 0.5, min_thickness: float = 0.3
                 ) -> list[Column]:
    """Free-standing pillars and fins, most slender first (one per island chain).
    Islands thinner than ``min_thickness`` (slivers the slicer does not print, knife edges
    cut at a slant) are left out."""
    if not len(mesh):
        return []
    verts, faces = weld(mesh)
    z0, z1 = float(verts[:, 2].min()), float(verts[:, 2].max())
    step = max(step, (z1 - z0) / MAX_SECTIONS)
    prev: list[dict] = []
    chains: list[dict] = []
    for z in np.arange(z0 + step / 2, z1, step):
        z = float(z) + 1e-7                                # never exactly on a vertex
        cur = [i for i in section_islands(verts, faces, z) if i["thickness"] >= min_thickness]
        ci, pi = _overlaps(cur, prev)
        below, above = np.bincount(ci, minlength=len(cur)), np.bincount(pi, minlength=len(prev))
        under = np.full(len(cur), -1)
        under[ci] = pi
        for k, isl in enumerate(cur):
            p = prev[under[k]] if below[k] == 1 and above[under[k]] == 1 else None
            if p is None or p["thickness"] >= NARROWING * isl["thickness"]:
                chains.append({"foot": [], "thickness": []})
                isl["chain"] = chains[-1]
            else:
                isl["chain"] = p["chain"]
            c = isl["chain"]
            c["foot"].append(z - step / 2)
            c["thickness"].append(isl["thickness"])
            c["top"] = [*isl["centre"], z]
        prev = cur
    out = []
    for c in chains:
        height, thick = c["top"][2] - np.array(c["foot"]), np.array(c["thickness"])
        k = int(np.argmax(height / thick))
        out.append(Column(float(height[k]), float(thick[k]), float(height[k] / thick[k]),
                          [float(x) for x in c["top"]]))
    return sorted(out, key=lambda c: -c.ratio)


def find_plates(sample_tris: np.ndarray, thickness: np.ndarray, kind: np.ndarray,
                bed_z: float, *, skin_kind: int = 1, resolution: float = 1.0) -> list[Plate]:
    """Plates off the bed from the wall check's samples, most slender first."""
    if sample_tris is None or not len(sample_tris):
        return []
    v = sample_tris
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    c = v.mean(axis=1)
    sel = np.flatnonzero((kind == skin_kind) & np.isfinite(thickness) & (n[:, 2] < 0)
                         & (v[:, :, 2].min(axis=1) > bed_z + 0.05))
    if not len(sel):
        return []
    tree = cKDTree(c[sel])
    pairs = tree.query_pairs(1.5 * resolution, output_type="ndarray")
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                   shape=(len(sel), len(sel)))
    label = connected_components(g, directed=False)[1]
    out = []
    for lab in np.unique(label):
        m = sel[label == lab]
        a = float(area[m].sum())
        if a < 4 * resolution ** 2:
            continue
        span = 2.0 * math.sqrt(a / math.pi)
        t = float(np.median(thickness[m]))
        centre = (c[m] * area[m, None]).sum(axis=0) / a
        out.append(Plate(span, t, span / t, [float(x) for x in centre]))
    return sorted(out, key=lambda p: -p.ratio)
