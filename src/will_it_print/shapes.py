"""Small closed meshes made from numbers alone, for tests and examples (no CAD kernel).

Every shape comes out with outward normals (checked by its signed volume).
"""
from __future__ import annotations

import math

import numpy as np

from .mesh import Mesh


def _outward(tris: np.ndarray) -> Mesh:
    vol = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()
    return Mesh(tris if vol >= 0 else tris[:, ::-1])


def _drop_degenerate(tris: np.ndarray) -> np.ndarray:
    same = ((tris[:, 0] == tris[:, 1]).all(1) | (tris[:, 1] == tris[:, 2]).all(1)
            | (tris[:, 2] == tris[:, 0]).all(1))
    return tris[~same]


def extrude(polygon: list[tuple[float, float]], depth: float) -> Mesh:
    """A CONVEX polygon in the XZ plane, extruded along +Y by ``depth`` (the caps are fanned
    from the centroid, which only closes a convex outline correctly)."""
    p = np.asarray(polygon, dtype=float)
    n = len(p)
    xz0 = np.column_stack([p[:, 0], np.zeros(n), p[:, 1]])
    xz1 = xz0 + [0.0, depth, 0.0]
    tris = []
    c0, c1 = xz0.mean(axis=0), xz1.mean(axis=0)
    for i in range(n):
        j = (i + 1) % n
        tris += [[xz0[i], xz0[j], xz1[j]], [xz0[i], xz1[j], xz1[i]]]   # side
        tris += [[c0, xz0[j], xz0[i]], [c1, xz1[i], xz1[j]]]           # caps, fanned
    return _outward(np.asarray(tris))


def box(size=(10.0, 10.0, 10.0), origin=(0.0, 0.0, 0.0)) -> Mesh:
    sx, sy, sz = size
    return Mesh(extrude([(0, 0), (sx, 0), (sx, sz), (0, sz)], sy).tris + np.asarray(origin))


def hollow_box(size=(20.0, 20.0, 20.0), wall: float = 1.0) -> Mesh:
    """A closed box with a closed void inside: two shells, the wall ``wall`` everywhere."""
    outer = box(size).tris
    inner = box(tuple(s - 2 * wall for s in size), (wall, wall, wall)).tris[:, ::-1]
    return Mesh(np.concatenate([outer, inner]))


def revolve(profile: list[tuple[float, float]], segments: int = 96) -> Mesh:
    """A closed (r, z) profile turned about the Z axis. Points with r = 0 close the solid
    on the axis."""
    pr = np.asarray(profile, dtype=float)
    ang = np.arange(segments) * (2 * math.pi / segments)
    cs, sn = np.cos(ang), np.sin(ang)

    def ring(r: float, z: float) -> np.ndarray:
        if r == 0.0:
            return np.zeros((segments, 3)) + [0.0, 0.0, z]
        return np.column_stack([r * cs, r * sn, np.full(segments, z)])

    rings = [ring(r, z) for r, z in pr]
    tris = []
    for j in range(len(pr)):
        a, b = rings[j], rings[(j + 1) % len(pr)]
        for i in range(segments):
            k = (i + 1) % segments
            tris += [[a[i], a[k], b[k]], [a[i], b[k], b[i]]]
    return _outward(_drop_degenerate(np.asarray(tris)))


def tube(r_out: float = 10.0, wall: float = 1.5, height: float = 20.0,
         segments: int = 96) -> Mesh:
    r_in = r_out - wall
    return revolve([(r_in, 0.0), (r_out, 0.0), (r_out, height), (r_in, height)], segments)


def pot(radius: float = 40.0, height: float = 60.0, wall: float = 1.6, floor: float = 2.0,
        flare: float = 8.0, lip: float = 1.2, segments: int = 128) -> Mesh:
    """A plain flared pot with a rolled lip: the demo part (not anyone's product)."""
    r0, r1 = radius, radius + flare
    prof = [(0.0, 0.0), (r0, 0.0), (r1, height - 4.0), (r1 + lip, height - 2.5),
            (r1 + lip, height), (r1 - wall, height), (r0 - wall + 0.4, floor + 1.0),
            (r0 - wall - 1.0, floor), (0.0, floor)]
    return revolve(prof, segments)
