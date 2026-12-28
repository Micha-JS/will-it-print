"""Is a point inside a closed mesh? Counted along a ray straight up."""
from __future__ import annotations

import numpy as np

OUT_MM = 0.01           # bodies closer than this touch
_PAIRS = 4_000_000      # point-triangle pairs tested at once


def is_buried(p: np.ndarray, n: np.ndarray, solid: np.ndarray) -> np.ndarray:
    """Per point ``p`` on a surface with outward normal ``n``: is the outside material?"""
    return winding_above(p + OUT_MM * n, solid) >= 1


def winding_above(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """For each point, the surfaces of ``t`` straight above it: facing up counts 1, facing
    down -1. The sum is 1 inside a sound body, 0 outside."""
    out = np.zeros(len(p), dtype=np.int64)
    nz = ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
          - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0]))
    t, nz = t[nz != 0], nz[nz != 0]
    if not len(p) or not len(t):
        return out
    # Points and triangles go into square cells of the plan view; each point meets only the
    # triangles whose box touches its cell.
    lo, hi = t[:, :, :2].min(axis=1), t[:, :, :2].max(axis=1)
    top = t[:, :, 2].max(axis=1)
    x0, x1 = lo.min(axis=0), hi.max(axis=0)
    side = int(np.clip(np.sqrt(len(t)), 1, 512))
    cell = np.maximum((x1 - x0) / side, 1e-9)

    def at(xy: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((xy - x0) / cell), 0, side - 1).astype(np.int64)

    c0, span = at(lo), at(hi) - at(lo) + 1
    count = span.prod(axis=1)
    tri = np.repeat(np.arange(len(t)), count)
    k = np.arange(len(tri)) - np.repeat(np.cumsum(count) - count, count)
    key = (c0[tri, 0] + k // span[tri, 1]) * side + c0[tri, 1] + k % span[tri, 1]
    order = np.argsort(key, kind="stable")
    key, tri = key[order], tri[order]
    cp = at(p[:, :2])
    kp = cp[:, 0] * side + cp[:, 1]
    first = np.searchsorted(key, kp)
    many = np.searchsorted(key, kp, side="right") - first
    ends = np.cumsum(many)
    i0 = 0
    while i0 < len(p):
        done = ends[i0 - 1] if i0 else 0
        i1 = max(i0 + 1, int(np.searchsorted(ends, done + _PAIRS, side="right")))
        m = many[i0:i1]
        pi = np.repeat(np.arange(i0, i1), m)
        j = tri[np.repeat(first[i0:i1], m) + np.arange(len(pi)) - np.repeat(np.cumsum(m) - m, m)]
        # most pairs fall out on the triangle's box
        x, y = p[pi, 0], p[pi, 1]
        may = ((lo[j, 0] <= x) & (x <= hi[j, 0]) & (lo[j, 1] <= y) & (y <= hi[j, 1])
               & (top[j] > p[pi, 2]))
        pi, j = pi[may], j[may]
        q, v = p[pi], t[j]
        odd = np.zeros(len(pi), dtype=bool)
        for e in range(3):
            odd ^= _crosses(q, v[:, e], v[:, (e + 1) % 3])
        pi, q, v, up = pi[odd], q[odd], v[odd], nz[j[odd]]
        a, b, c = v[:, 0], v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
        d = q[:, :2] - a[:, :2]
        z = (a[:, 2] + ((d[:, 0] * c[:, 1] - d[:, 1] * c[:, 0]) * b[:, 2]
                        + (b[:, 0] * d[:, 1] - b[:, 1] * d[:, 0]) * c[:, 2]) / up)
        above = z > q[:, 2]
        out += np.bincount(pi[above], np.sign(up[above]), len(p)).astype(np.int64)
        i0 = i1
    return out


def _crosses(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Does the edge a-b pass the point on its +x side, in plan view? The same edge gives
    the same answer from both its triangles (the ends are put in order first), so a point is
    never in both of two neighbours, nor in neither."""
    swap = ((a[:, 1] > b[:, 1]) | ((a[:, 1] == b[:, 1]) & (a[:, 0] > b[:, 0])))[:, None]
    lo, hi = np.where(swap, b, a), np.where(swap, a, b)
    in_y = (lo[:, 1] <= q[:, 1]) & (q[:, 1] < hi[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        x = lo[:, 0] + (q[:, 1] - lo[:, 1]) / (hi[:, 1] - lo[:, 1]) * (hi[:, 0] - lo[:, 0])
    return in_y & (x > q[:, 0])
