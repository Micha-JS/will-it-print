"""Is a point inside a closed mesh? Counted along a ray straight up."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np

OUT_MM = 0.01           # bodies closer than this touch
_PAIRS = 4_000_000      # point-triangle pairs tested at once
_CELLS = 512            # grid cells along each side, at most


def is_buried(p: np.ndarray, n: np.ndarray, solid: np.ndarray | Above) -> np.ndarray:
    """Per point ``p`` on a surface with outward normal ``n``: is the outside material?"""
    solid = solid if isinstance(solid, Above) else Above(solid)
    return solid.winding(p + OUT_MM * n) >= 1


def winding_above(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``Above(t).winding(p)``, for a mesh asked once."""
    return Above(t).winding(p)


class Above:
    """The triangles ``t``, sorted into a grid in plan view so that what lies straight above
    a point is found quickly. Building it costs as much as asking for as many points as there
    are triangles: build it once and ask it often."""

    def __init__(self, t: np.ndarray) -> None:
        nz = ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
              - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0]))
        self.row = np.flatnonzero(nz)           # a vertical triangle is above nothing
        self.t, self.nz = t[self.row], nz[self.row]
        if not len(self.row):
            return
        self.lo, self.hi = self.t[:, :, :2].min(axis=1), self.t[:, :, :2].max(axis=1)
        self.top = self.t[:, :, 2].max(axis=1)
        self.x0, x1 = self.lo.min(axis=0), self.hi.max(axis=0)
        self.side = int(np.clip(np.sqrt(len(self.t)), 1, _CELLS))
        self.cell = np.maximum((x1 - self.x0) / self.side, 1e-9)
        tri, cx, cy = self._cells()
        key = cx * self.side + cy
        order = np.argsort(key, kind="stable")
        self.key, self.tri = key[order], tri[order]

    def _at(self, v: np.ndarray, axis: int) -> np.ndarray:
        c = np.floor((v - self.x0[axis]) / self.cell[axis])
        return np.clip(c, 0, self.side - 1).astype(np.int64)

    def _cells(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(triangle, column, row)`` of the cells each triangle passes through. Not those
        of its box: the box of a long needle lying askew is most of the grid."""
        c0, c1 = self._at(self.lo[:, 0], 0), self._at(self.hi[:, 0], 0)
        tri, k = _spread(c1 - c0 + 1)
        col = c0[tri] + k
        # its part within the column's strip runs from the lowest to the highest point of
        # its three edges there
        pad = 1e-6 * self.cell
        xa = self.x0[0] + col * self.cell[0] - pad[0]
        xb = xa + self.cell[0] + 2.0 * pad[0]
        y0, y1 = np.full(len(tri), np.inf), np.full(len(tri), -np.inf)
        for e in range(3):
            a, b = self.t[tri, e], self.t[tri, (e + 1) % 3]
            dx = b[:, 0] - a[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                u, v = (xa - a[:, 0]) / dx, (xb - a[:, 0]) / dx
            flat = dx == 0
            u, v = np.where(flat, 0.0, np.minimum(u, v)), np.where(flat, 1.0, np.maximum(u, v))
            meets = np.where(flat, (a[:, 0] >= xa) & (a[:, 0] <= xb), (v >= 0) & (u <= 1))
            for s in (np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)):
                y = a[:, 1] + s * (b[:, 1] - a[:, 1])
                y0 = np.where(meets, np.minimum(y0, y), y0)
                y1 = np.where(meets, np.maximum(y1, y), y1)
        some = y0 <= y1
        tri, col, y0, y1 = tri[some], col[some], y0[some], y1[some]
        r0, r1 = self._at(y0 - pad[1], 1), self._at(y1 + pad[1], 1)
        i, k = _spread(r1 - r0 + 1)
        return tri[i], col[i], r0[i] + k

    def _hits(self, p: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """``(point, triangle, height)`` of every triangle straight above a point."""
        if not len(p) or not len(self.row):
            return
        kp = self._at(p[:, 0], 0) * self.side + self._at(p[:, 1], 1)
        first = np.searchsorted(self.key, kp)
        many = np.searchsorted(self.key, kp, side="right") - first
        ends = np.cumsum(many)
        i0 = 0
        while i0 < len(p):
            done = ends[i0 - 1] if i0 else 0
            i1 = max(i0 + 1, int(np.searchsorted(ends, done + _PAIRS, side="right")))
            i, k = _spread(many[i0:i1])
            pi = i0 + i
            j = self.tri[first[pi] + k]
            # most pairs fall out on the triangle's box
            x, y = p[pi, 0], p[pi, 1]
            may = ((self.lo[j, 0] <= x) & (x <= self.hi[j, 0])
                   & (self.lo[j, 1] <= y) & (y <= self.hi[j, 1]) & (self.top[j] > p[pi, 2]))
            pi, j = pi[may], j[may]
            q, v = p[pi], self.t[j]
            odd = np.zeros(len(pi), dtype=bool)
            for e in range(3):
                odd ^= _crosses(q, v[:, e], v[:, (e + 1) % 3])
            pi, q, v, j = pi[odd], q[odd], v[odd], j[odd]
            a, b, c = v[:, 0], v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
            d = q[:, :2] - a[:, :2]
            z = (a[:, 2] + ((d[:, 0] * c[:, 1] - d[:, 1] * c[:, 0]) * b[:, 2]
                            + (b[:, 0] * d[:, 1] - b[:, 1] * d[:, 0]) * c[:, 2]) / self.nz[j])
            above = z > q[:, 2]
            yield pi[above], j[above], z[above]
            i0 = i1

    def winding(self, p: np.ndarray) -> np.ndarray:
        """For each point, the surfaces straight above it: facing up counts 1, facing down
        -1. The sum is 1 inside a sound body, 0 outside."""
        out = np.zeros(len(p), dtype=np.int64)
        for pi, j, _ in self._hits(p):
            out += np.bincount(pi, np.sign(self.nz[j]), len(p)).astype(np.int64)
        return out

    def lowest(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each point, the first triangle straight above it and its height there; -1 and
        ``inf`` when there is none."""
        which, height = np.full(len(p), -1), np.full(len(p), np.inf)
        for pi, j, z in self._hits(p):
            order = np.lexsort((z, pi))
            pi, j, z = pi[order], j[order], z[order]
            one = np.flatnonzero(np.diff(pi, prepend=-1))
            which[pi[one]], height[pi[one]] = self.row[j[one]], z[one]
        return which, height


def _spread(count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers repeated ``count`` times, and 0, 1, 2 ... within each."""
    i = np.repeat(np.arange(len(count)), count)
    return i, np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count)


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
