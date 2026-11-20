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


def prism(polygon: list[tuple[float, float]], depth: float) -> Mesh:
    """Any SIMPLE polygon (no self-crossing, convex or not) in the XZ plane, extruded along
    +Y by ``depth``. The caps are cut into triangles by ear clipping."""
    p = np.asarray(polygon, dtype=float)
    n = len(p)
    xz0 = np.column_stack([p[:, 0], np.zeros(n), p[:, 1]])
    xz1 = xz0 + [0.0, depth, 0.0]
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [[xz0[i], xz0[j], xz1[j]], [xz0[i], xz1[j], xz1[i]]]   # side
    for a, b, c in _ear_clip(p):
        tris += [[xz0[c], xz0[b], xz0[a]], [xz1[a], xz1[b], xz1[c]]]   # caps
    return _outward(np.asarray(tris))


def _ear_clip(p: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangles of a simple polygon, each wound like the polygon itself."""
    signed = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    ccw = signed > 0
    idx = list(range(len(p))) if ccw else list(range(len(p)))[::-1]

    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    out = []
    while len(idx) > 3:
        for i in range(len(idx)):
            a, b, c = idx[i - 1], idx[i], idx[(i + 1) % len(idx)]
            if cross(p[a], p[b], p[c]) <= 1e-12:              # reflex or straight corner
                continue
            inside = any(cross(p[a], p[b], p[q]) >= 0 and cross(p[b], p[c], p[q]) >= 0
                         and cross(p[c], p[a], p[q]) >= 0
                         for q in idx if q not in (a, b, c))
            if inside:
                continue
            out.append((a, b, c))
            idx.pop(i)
            break
        else:
            raise ValueError("not a simple polygon")
    out.append(tuple(idx))
    return out if ccw else [(c, b, a) for a, b, c in out]


def bridge_block(span: float = 20.0, depth: float = 10.0, height: float = 10.0,
                 pillar: float = 5.0, deck: float = 3.0) -> Mesh:
    """Two pillars ``span`` apart carrying a flat deck: the underside of the deck is a
    bridge held on both long sides, free at the two open ends."""
    w = 2 * pillar + span
    return prism([(0, 0), (pillar, 0), (pillar, height), (pillar + span, height),
                  (pillar + span, 0), (w, 0), (w, height + deck), (0, height + deck)], depth)


def ledge(reach: float = 20.0, depth: float = 10.0, height: float = 10.0,
          post: float = 5.0, deck: float = 3.0) -> Mesh:
    """A post with a deck sticking out ``reach`` to one side: its underside is held on one
    side only, so it is an overhang, not a bridge."""
    return prism([(0, 0), (post, 0), (post, height), (post + reach, height),
                  (post + reach, height + deck), (0, height + deck)], depth)


def holed_block(size: float = 20.0, d: float = 6.0, depth: float = 10.0,
                segments: int = 32) -> Mesh:
    """A square block standing on the bed with a round hole of diameter ``d`` straight
    through it along Y: a hole lying flat. ``segments`` must be a multiple of 8, so the
    block's corners fall on the rays that build the caps."""
    if segments % 8:
        raise ValueError("segments must be a multiple of 8")
    h = size / 2.0
    ang = np.arange(segments) * (2 * math.pi / segments)
    cs, sn = np.cos(ang), np.sin(ang)
    inner = np.column_stack([h + d / 2 * cs, h + d / 2 * sn])
    k = h / np.maximum(np.abs(cs), np.abs(sn))           # ray from the centre to the square
    outer = np.column_stack([h + k * cs, h + k * sn])

    def at(xz, y):
        return np.column_stack([xz[:, 0], np.full(len(xz), y), xz[:, 1]])

    i0, i1, o0, o1 = at(inner, 0.0), at(inner, depth), at(outer, 0.0), at(outer, depth)
    tris = []
    for i in range(segments):
        j = (i + 1) % segments
        tris += [[o0[i], o0[j], o1[j]], [o0[i], o1[j], o1[i]]]      # outside
        tris += [[i0[j], i0[i], i1[i]], [i0[j], i1[i], i1[j]]]      # the bore
        tris += [[i0[i], o0[j], o0[i]], [i0[i], i0[j], o0[j]]]      # front cap
        tris += [[i1[i], o1[i], o1[j]], [i1[i], o1[j], i1[j]]]      # back cap
    return _outward(_drop_degenerate(np.asarray(tris)))


def rounded_foot(size: float = 20.0, r: float = 5.0, depth: float = 10.0,
                 segments: int = 16) -> Mesh:
    """A block whose bottom edge on one side is rounded with radius ``r``: the rounding
    hangs over the bed, steeper than 45° near its foot."""
    arc = [(r - r * math.cos(t), r - r * math.sin(t))
           for t in np.linspace(0.0, math.pi / 2, segments + 1)]   # (0, r) down to (r, 0)
    return prism(arc + [(size, 0.0), (size, size), (0.0, size)], depth)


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
