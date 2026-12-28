"""Several bodies in one part: which of their surfaces are really surfaces.

A part is often put together from bodies that touch or overlap: the components of a 3MF
object, or shells pushed into each other in an STL. The slicer prints their union. Measured
one by one, though, the underside of a knob set on a plate hangs in the air, and a knob
sunk 0.2 mm into the plate makes a floor 0.2 mm thick. Neither is there in the print.

METHOD. A point just outside a triangle (``OUT_MM`` along its normal) is in the air when the
triangle is a true surface. When it is inside material, the triangle is BURIED: it lies in
another body or against it. Inside or not is counted along a ray straight up: surfaces
crossed from below, less those crossed from above. Triangles only partly buried are split
until the pieces along the border are a fifth of ``resolution``; the split goes through
shared edges, so the surface stays closed.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .inside import OUT_MM, is_buried
from .manifold import shell_labels
from .mesh import Mesh, neighbours, weld
from .wall import refine_tracked

FINER = 0.2             # pieces along a border, as a share of the resolution
_ROUNDS = 14            # halvings of an edge, at most: 1 mm pieces from 16 m


def expose(mesh: Mesh, resolution: float = 1.0) -> Mesh:
    """``mesh`` with ``buried`` set, its partly buried triangles split; ``mesh`` itself when
    nothing in it is buried."""
    close = _near_another(mesh)
    if not close.any():
        return mesh
    solid = mesh.tris

    def share(m: Mesh, rows: np.ndarray, size: float) -> np.ndarray:
        t, parent = refine_tracked(m.tris[rows], size)
        s = Mesh(t)
        inside = is_buried(t.mean(axis=1), s.normals, solid)
        return (np.bincount(parent, s.areas * inside, len(rows))
                / np.maximum(np.bincount(parent, s.areas, len(rows)), 1e-30))

    def coarse(m: Mesh, rows: np.ndarray, origin: np.ndarray) -> np.ndarray:
        out, ask = np.zeros(len(rows)), np.flatnonzero(close[origin])
        out[ask] = share(m, rows[ask], resolution)
        return out

    out, part, _ = split_mixed(mesh, coarse, resolution)
    if not (part >= 0.5).any():
        return mesh
    # The border is now known to a sample. How far something sticks out over another body is
    # judged in line widths, so the pieces along the border are cut once more, finer.
    verts, faces = weld(out)
    nb = neighbours(faces, verts)
    inside = part >= 0.5
    border = ((nb >= 0) & (inside[nb] != inside[:, None])).any(axis=1)

    def fine(m: Mesh, rows: np.ndarray, origin: np.ndarray) -> np.ndarray:
        if m is not out:
            return share(m, rows, resolution * FINER)
        s = inside.astype(float)
        s[border] = share(m, np.flatnonzero(border), resolution * FINER)
        return s

    out, part, _ = split_mixed(out, fine, resolution * FINER)
    return replace(out, buried=part >= 0.5)


def _near_another(mesh: Mesh) -> np.ndarray:
    """Per triangle: does its box meet the box round another shell?"""
    label, n = shell_labels(mesh)
    out = np.zeros(len(mesh), dtype=bool)
    if n < 2:
        return out
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, label, mesh.tris.min(axis=1))
    np.maximum.at(hi, label, mesh.tris.max(axis=1))
    lo, hi = lo - OUT_MM, hi + OUT_MM
    t0, t1 = mesh.tris.min(axis=1), mesh.tris.max(axis=1)
    order = np.argsort(label, kind="stable")
    cuts = np.searchsorted(label[order], np.arange(n + 1))
    by_x = np.argsort(lo[:, 0], kind="stable")
    for i in range(n):
        cand = by_x[:np.searchsorted(lo[by_x, 0], hi[i, 0], side="right")]
        cand = cand[(lo[cand] <= hi[i]).all(axis=1) & (hi[cand] >= lo[i]).all(axis=1)]
        mine = order[cuts[i]:cuts[i + 1]]
        for j in cand[cand != i]:
            out[mine] |= ((t0[mine] <= hi[j]) & (t1[mine] >= lo[j])).all(axis=1)
    return out


def split_mixed(mesh: Mesh, share: Callable[[Mesh, np.ndarray, np.ndarray], np.ndarray],
                resolution: float) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """Split the triangles only partly of a kind until their edges are no longer than
    ``resolution``. ``share(mesh, rows, origin)`` says how much of each of those triangles is
    of the kind, 0 to 1; ``origin`` is the input triangle each was cut from. Returns the
    mesh, the share of every triangle and its origin."""
    origin = np.arange(len(mesh))
    s = share(mesh, origin, origin)
    for _ in range(_ROUNDS):
        split = _split(mesh, (s > 0.02) & (s < 0.98), resolution)
        if split is None:
            break
        mesh, of, new = split
        s, origin = s[of], origin[of]
        s[new] = share(mesh, new, origin[new])
    return mesh, s, origin


def _split(mesh: Mesh, marked: np.ndarray, longest: float
           ) -> tuple[Mesh, np.ndarray, np.ndarray] | None:
    """Halve every edge of the ``marked`` triangles longer than ``longest``, in both
    triangles that share it, so no gap opens. Returns the mesh, for each triangle the one it
    came from, and which triangles are new; None when there is no such edge."""
    verts, faces = weld(mesh)
    t = mesh.tris
    ln = np.linalg.norm(t[:, [1, 2, 0]] - t, axis=2)
    a, b = faces, faces[:, [1, 2, 0]]
    key = np.minimum(a, b).astype(np.int64) * len(verts) + np.maximum(a, b)
    want = marked[:, None] & (ln > longest)
    if not want.any():
        return None
    cut = np.isin(key, np.unique(key[want]))
    # the middle of an edge is the same number from both sides
    mid = 0.5 * (t + t[:, [1, 2, 0]])
    n = cut.sum(axis=1)
    out, of = [t[n == 0]], [np.flatnonzero(n == 0)]

    def add(rows: np.ndarray, *corners: np.ndarray) -> None:
        out.append(np.stack(corners, axis=1))
        of.append(rows)

    for k in range(3):
        k1, k2 = (k + 1) % 3, (k + 2) % 3
        r = np.flatnonzero((n == 1) & cut[:, k])                 # one edge: two halves
        add(r, t[r, k], mid[r, k], t[r, k2])
        add(r, mid[r, k], t[r, k1], t[r, k2])
        r = np.flatnonzero((n == 2) & ~cut[:, k])                # two: a tip and a quad
        add(r, mid[r, k1], t[r, k2], mid[r, k2])
        add(r, t[r, k], t[r, k1], mid[r, k1])
        add(r, t[r, k], mid[r, k1], mid[r, k2])
    r = np.flatnonzero(n == 3)
    for k in range(3):
        add(r, t[r, k], mid[r, k], mid[r, (k + 2) % 3])
    add(r, mid[r, 0], mid[r, 1], mid[r, 2])
    of = np.concatenate(of)
    split = Mesh(np.concatenate(out), *(None if x is None else x[of]
                                        for x in (mesh.bodies, mesh.buried)))
    return split, of, np.arange(len(out[0]), len(of))
