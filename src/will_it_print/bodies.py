"""Several bodies in one part: which of their surfaces are really surfaces.

A part is often put together from bodies that touch or overlap: the components of a 3MF
object, or shells pushed into each other in an STL. The slicer prints their union. Measured
one by one, though, the underside of a knob set on a plate hangs in the air, and a knob
sunk 0.2 mm into the plate makes a floor 0.2 mm thick. Neither is there in the print.

METHOD. A point just outside a triangle (``OUT_MM`` along its normal) is in the air when the
triangle is a true surface. When it is inside material, the triangle is BURIED: it lies in
another body or against it. Inside or not is counted along a ray straight up: surfaces
crossed from below, less those crossed from above.

A triangle can only be partly buried where another body's surface passes through it, moved
out by ``OUT_MM``. Those crossing lines are worked out exactly, and only the triangles they
run through are split, until the pieces along a line are a fifth of ``resolution``. Every
other triangle is one or the other as a whole, however large it is, so one point tells. The
split goes through shared edges, so the surface stays closed.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .inside import OUT_MM, Above, _spread, is_buried
from .manifold import shell_labels
from .mesh import Mesh, weld
from .wall import refine_tracked

FINER = 0.2             # pieces along a border, as a share of the resolution
NEAR_MM = 2.0 * OUT_MM  # a border closer to an edge than this runs along it
MAX_BORDER = 100_000    # pieces along all borders; a longer one is cut more coarsely
_ROUNDS = 40            # rounds of splitting, at most
_PAIRS = 4_000_000      # pairs of triangles tested at once
_BOX_MM = 8.0           # triangles are cut to this for the search for pairs, at most


def expose(mesh: Mesh, resolution: float = 1.0) -> Mesh:
    """``mesh`` with ``buried`` set, its partly buried triangles split; ``mesh`` itself when
    nothing in it is buried."""
    label, n = shell_labels(mesh)
    if n < 2:
        return mesh
    boxes = _boxes(mesh.tris, label, n)
    close = _near_another(mesh.tris, label, boxes)
    if not close.any():
        return mesh
    of, a, b = _crossing_lines(mesh, np.flatnonzero(close), label, boxes, resolution)
    size = max(resolution * FINER, float(np.linalg.norm(b - a, axis=1).sum()) / MAX_BORDER)
    out, origin = _split_along(mesh, of, a, b, size)
    buried = np.zeros(len(out), dtype=bool)
    ask = np.flatnonzero(close[origin])
    buried[ask] = is_buried(out.tris[ask].mean(axis=1), out.normals[ask], Above(mesh.tris))
    return replace(out, buried=buried) if buried.any() else mesh


def _boxes(t: np.ndarray, label: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The box round each shell."""
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, label, t.min(axis=1))
    np.maximum.at(hi, label, t.max(axis=1))
    return lo - OUT_MM, hi + OUT_MM


def _near_another(t: np.ndarray, label: np.ndarray,
                  boxes: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Per triangle: does its box meet the box round another shell?"""
    out = np.zeros(len(t), dtype=bool)
    lo, hi = boxes
    t0, t1 = t.min(axis=1), t.max(axis=1)
    order = np.argsort(label, kind="stable")
    cuts = np.searchsorted(label[order], np.arange(len(lo) + 1))
    by_x = np.argsort(lo[:, 0], kind="stable")
    for i in range(len(lo)):
        cand = by_x[:np.searchsorted(lo[by_x, 0], hi[i, 0], side="right")]
        cand = cand[(lo[cand] <= hi[i]).all(axis=1) & (hi[cand] >= lo[i]).all(axis=1)]
        mine = order[cuts[i]:cuts[i + 1]]
        for j in cand[cand != i]:
            out[mine] |= ((t0[mine] <= hi[j]) & (t1[mine] >= lo[j])).all(axis=1)
    return out


# --- where the surface of one body runs through a triangle of another ----------------------

def _crossing_lines(mesh: Mesh, rows: np.ndarray, label: np.ndarray,
                    boxes: tuple[np.ndarray, np.ndarray], resolution: float
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(triangle, start, end)`` of every line along which a triangle of another shell cuts
    through one of ``rows``, once that is moved out by ``OUT_MM``."""
    rows = rows[mesh.areas[rows] > 1e-12]
    t = mesh.tris
    if not len(rows):
        return np.zeros(0, dtype=int), np.zeros((0, 3)), np.zeros((0, 3))
    ln = np.linalg.norm(t[rows][:, [1, 2, 0]] - t[rows], axis=2)
    # Pairs are looked for with boxes, in a grid. The box of a long triangle lying askew
    # holds everything, so for this the triangles are cut small.
    cell = min(np.median(ln.max(axis=1)), 8.0 * np.median(ln.min(axis=1)))
    cell = float(np.clip(cell, resolution, max(_BOX_MM, resolution)))
    small, of = refine_tracked(t[rows], cell)
    of = rows[of]
    near = _near_another(small, label[of], boxes)
    small, of = small[near], of[near]
    found = [(np.zeros(0, dtype=int), np.zeros((0, 3)), np.zeros((0, 3)))]
    seen = np.zeros(0, dtype=np.int64)
    for i, j in _box_pairs(small.min(axis=1) - OUT_MM, small.max(axis=1) + OUT_MM,
                           label[of], cell + 2 * OUT_MM):
        key = np.setdiff1d(of[i] * len(t) + of[j], seen)        # each pair once
        seen = np.union1d(seen, key)
        i, j = key // len(t), key % len(t)
        a, b, ok = _cut_line(t[i], mesh.normals[i], t[j])
        i, a, b = i[ok], a[ok], b[ok]
        ok, _ = _runs_through(t[i], mesh.normals[i], a, b)
        found.append((i[ok], a[ok], b[ok]))
    return tuple(np.concatenate(x) for x in zip(*found))


def _box_pairs(lo: np.ndarray, hi: np.ndarray, label: np.ndarray, cell: float):
    """Ordered pairs ``(i, j)`` of boxes that meet, of different ``label``, some at a time."""
    if not len(lo):
        return
    c0 = np.floor((lo - lo.min(axis=0)) / cell).astype(np.int64)
    c1 = np.floor((hi - lo.min(axis=0)) / cell).astype(np.int64)
    span, dims = c1 - c0 + 1, c1.max(axis=0) + 1
    box, k = _spread(span.prod(axis=1))
    s = span[box]
    at = c0[box] + np.column_stack([k // (s[:, 1] * s[:, 2]), k // s[:, 2] % s[:, 1],
                                    k % s[:, 2]])
    key = (at[:, 0] * dims[1] + at[:, 1]) * dims[2] + at[:, 2]
    order = np.argsort(key, kind="stable")
    key, box = key[order], box[order]
    first = np.searchsorted(key, key)
    many = np.searchsorted(key, key, side="right") - first
    ends = np.cumsum(many)
    i0 = 0
    while i0 < len(box):
        done = ends[i0 - 1] if i0 else 0
        i1 = max(i0 + 1, int(np.searchsorted(ends, done + _PAIRS, side="right")))
        e, k = _spread(many[i0:i1])
        i, j = box[i0 + e], box[first[i0 + e] + k]
        ok = label[i] != label[j]
        i, j = i[ok], j[ok]
        ok = (lo[i] <= hi[j]).all(axis=1) & (hi[i] >= lo[j]).all(axis=1)
        yield i[ok], j[ok]
        i0 = i1


def _cut_line(t: np.ndarray, n: np.ndarray, u: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where triangle ``u[i]`` passes the plane of ``t[i]`` moved out by ``OUT_MM``: start
    and end (moved back into the plane of ``t[i]``), and whether it does."""
    d = np.einsum("ijk,ik->ij", u - t[:, :1], n) - OUT_MM
    up = d >= 0
    count = up.sum(axis=1)
    ok = (count == 1) | (count == 2)
    lone = np.where(count == 1, up.argmax(axis=1), (~up).argmax(axis=1))
    r = np.arange(len(t))
    ends = []
    for k in (1, 2):
        o = (lone + k) % 3
        dl, do = d[r, lone], d[r, o]
        f = np.divide(dl, dl - do, out=np.zeros(len(t)), where=ok & (dl != do))
        ends.append(u[r, lone] + f[:, None] * (u[r, o] - u[r, lone]) - OUT_MM * n)
    return ends[0], ends[1], ok


def _runs_through(t: np.ndarray, n: np.ndarray, a: np.ndarray, b: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Does the line a-b, in the plane of ``t[i]``, run through its inside? Along an edge, or
    closer to one than counts, is not through. Also where it crosses each edge, as a share of
    the edge's length; NaN where it does not, or too close to a corner to cut there."""
    e = t[:, [1, 2, 0]] - t
    ln = np.maximum(np.linalg.norm(e, axis=2), 1e-30)
    twice = np.einsum("ij,ij->i", np.cross(e[:, 0], e[:, 1]), n)
    margin = np.minimum(NEAR_MM, 0.2 * twice / ln.sum(axis=1))
    lo, hi = np.zeros(len(t)), np.ones(len(t))
    at = np.full((len(t), 3), np.nan)
    for k in range(3):
        inward = np.cross(n, e[:, k]) / ln[:, k, None]
        da = np.einsum("ij,ij->i", a - t[:, k], inward)
        db = np.einsum("ij,ij->i", b - t[:, k], inward)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = a + (da / (da - db))[:, None] * (b - a)
            s = np.einsum("ij,ij->i", x - t[:, k], e[:, k]) / ln[:, k] ** 2
            f = (da - margin) / (da - db)
        ok = ((da < 0) != (db < 0)) & (np.minimum(s, 1.0 - s) * ln[:, k] > NEAR_MM)
        at[ok, k] = s[ok]
        ia, ib = da >= margin, db >= margin
        lo = np.where(~ia & ib, np.maximum(lo, f), lo)
        hi = np.where(ia & ~ib, np.minimum(hi, f), hi)
        hi = np.where(~ia & ~ib, -1.0, hi)
    return hi > lo, at


# --- splitting -----------------------------------------------------------------------------

def _split_along(mesh: Mesh, of: np.ndarray, a: np.ndarray, b: np.ndarray, size: float
                 ) -> tuple[Mesh, np.ndarray]:
    """Split the triangles the lines ``a-b`` run through (``of``: which) along them. An edge
    is cut where a line crosses it; a triangle with a line inside that crosses no edge is
    halved, down to ``size``. Returns the mesh and the origin of each triangle."""
    if not len(of):
        return mesh, np.arange(len(mesh))
    row, line = of, np.arange(len(of))

    def where(m: Mesh, came: np.ndarray | None, _: np.ndarray | None) -> np.ndarray:
        nonlocal row, line
        if came is not None:            # a piece can only meet the lines its parent met
            order = np.argsort(row, kind="stable")
            row, line = row[order], line[order]
            first = np.searchsorted(row, came)
            i, k = _spread(np.searchsorted(row, came, side="right") - first)
            row, line = i, line[first[i] + k]
        through, at = _runs_through(m.tris[row], m.normals[row], a[line], b[line])
        row, line, at = row[through], line[through], at[through]
        at[_lengths(m)[row] <= size] = np.nan
        # close to the end of a long edge, first halve it: else it is cut slice by slice
        at[(at < 0.02) | (at > 0.98)] = 0.5
        # of several lines across an edge, the one nearest its middle goes first
        cut = np.full((len(m), 3), np.nan)
        for k in range(3):
            i = np.flatnonzero(np.isfinite(at[:, k]))
            i = i[np.argsort(-np.abs(at[i, k] - 0.5), kind="stable")]
            cut[row[i], k] = at[i, k]
        inside = np.bincount(row, minlength=len(m)) > 0
        return _halved(m, inside & np.isnan(cut).all(axis=1), size, cut)

    return _split_rounds(mesh, where)


def split_mixed(mesh: Mesh, share: Callable[[Mesh, np.ndarray, np.ndarray], np.ndarray],
                resolution: float, least_mm2: float) -> tuple[Mesh, np.ndarray]:
    """Halve the triangles only partly of a kind until their edges are no longer than
    ``resolution``. ``share(mesh, rows, origin)`` says how much of each of those triangles is
    of the kind, 0 to 1; ``origin`` is the input triangle each was cut from. A triangle with
    less than ``least_mm2`` of one kind is left whole. Returns the mesh and the origin of
    each triangle."""
    s, root = np.zeros(0), np.arange(len(mesh))

    def where(m: Mesh, came: np.ndarray | None, new: np.ndarray | None) -> np.ndarray:
        nonlocal s, root
        if came is None:
            s = share(m, root, root)
        else:
            s, root = s[came], root[came]
            rows = np.flatnonzero(new)
            s[rows] = share(m, rows, root[rows])
        return _halved(m, m.areas * np.minimum(s, 1.0 - s) >= least_mm2, resolution)

    return _split_rounds(mesh, where)


def _halved(mesh: Mesh, rows: np.ndarray, longest: float,
            cut: np.ndarray | None = None) -> np.ndarray:
    """Cuts (added to ``cut``) in the middle of the longest edge of each of ``rows``, while
    that is longer than ``longest``."""
    cut = np.full((len(mesh), 3), np.nan) if cut is None else cut
    ln = _lengths(mesh)
    cut[rows[:, None] & (ln > longest) & (ln >= 0.999 * ln.max(axis=1, keepdims=True))] = 0.5
    return cut


def _lengths(mesh: Mesh) -> np.ndarray:
    return np.linalg.norm(mesh.tris[:, [1, 2, 0]] - mesh.tris, axis=2)


def _split_rounds(mesh: Mesh, where: Callable[..., np.ndarray]) -> tuple[Mesh, np.ndarray]:
    """Cut edges round after round, in both triangles that share one, so no gap opens.
    ``where(mesh, came, new)`` gives per triangle and edge the place to cut it, as a share of
    its length, or NaN; ``came`` is the triangle of the last round each was cut from (None
    the first time), ``new`` says which are new. Returns the mesh and the origin of each
    triangle."""
    cut = where(mesh, None, None)
    first = np.isfinite(cut).any(axis=1)
    if not first.any():
        return mesh, np.arange(len(mesh))
    # Only these and their neighbours are ever cut: the rest of the mesh stays out of it.
    verts, faces = weld(mesh)
    key = _edges(faces)
    near = np.isin(key, key[first]).any(axis=1)
    keep, at = np.flatnonzero(~near), np.flatnonzero(near)
    part, came, new = _pick(mesh, at), at, np.zeros(len(at), dtype=bool)
    faces, n_vert = faces[at], len(verts)
    for _ in range(_ROUNDS):
        cut = where(part, came, new)
        cut[~first[at]] = np.nan
        if not np.isfinite(cut).any():
            break
        part, faces, n_vert, came, new = _split(part, faces, n_vert, cut)
        at = at[came]
    origin = np.concatenate([keep, at])
    return _pick(mesh, origin, np.concatenate([mesh.tris[keep], part.tris])), origin


def _pick(mesh: Mesh, rows: np.ndarray, tris: np.ndarray | None = None) -> Mesh:
    """The triangles ``rows`` of ``mesh``, or ``tris`` cut from them."""
    return Mesh(mesh.tris[rows] if tris is None else tris,
                *(None if x is None else x[rows] for x in (mesh.bodies, mesh.buried)))


def _edges(faces: np.ndarray) -> np.ndarray:
    """Per triangle and edge a number that both its triangles share."""
    a, b = faces, faces[:, [1, 2, 0]]
    return (np.minimum(a, b).astype(np.int64) << 32) + np.maximum(a, b)


def _split(mesh: Mesh, faces: np.ndarray, n_vert: int, cut_at: np.ndarray
           ) -> tuple[Mesh, np.ndarray, int, np.ndarray, np.ndarray]:
    """Cut the edges with a number in ``cut_at`` there, in both triangles that share one (a
    crossing goes before a middle). Returns the mesh, its faces and number of vertices, for
    each triangle the one it came from, and which triangles are new."""
    key, t = _edges(faces), mesh.tris
    i, k = np.nonzero(np.isfinite(cut_at))
    s = cut_at[i, k]
    order = np.lexsort((np.abs(s - 0.5) + (s == 0.5), key[i, k]))
    i, k = i[order], k[order]
    one = np.flatnonzero(np.diff(key[i, k], prepend=-1))
    i, k = i[one], k[one]
    # one place per edge, worked out once: the same number for both triangles
    a, b = t[i, k], t[i, (k + 1) % 3]
    place = a + cut_at[i, k][:, None] * (b - a)
    pos = np.minimum(np.searchsorted(key[i, k], key), len(i) - 1)
    cut, mid, mid_v = key[i, k][pos] == key, place[pos], n_vert + pos
    n = cut.sum(axis=1)
    whole = np.flatnonzero(n == 0)
    out, out_f, of = [t[whole]], [faces[whole]], [whole]

    def add(rows: np.ndarray, *corners: tuple[int, int]) -> None:
        """A piece of each of ``rows``; a corner is one of its own (0) or a cut (1)."""
        out.append(np.stack([(t, mid)[c][rows, k] for c, k in corners], axis=1))
        out_f.append(np.stack([(faces, mid_v)[c][rows, k] for c, k in corners], axis=1))
        of.append(rows)

    for k in range(3):
        k1, k2 = (k + 1) % 3, (k + 2) % 3
        r = np.flatnonzero((n == 1) & cut[:, k])                 # one edge: two parts
        add(r, (0, k), (1, k), (0, k2))
        add(r, (1, k), (0, k1), (0, k2))
        r = np.flatnonzero((n == 2) & ~cut[:, k])                # two: a tip and a quad
        add(r, (1, k1), (0, k2), (1, k2))
        add(r, (0, k), (0, k1), (1, k1))
        add(r, (0, k), (1, k1), (1, k2))
    r = np.flatnonzero(n == 3)
    for k in range(3):
        add(r, (0, k), (1, k), (1, (k + 2) % 3))
    add(r, (1, 0), (1, 1), (1, 2))
    of = np.concatenate(of)
    return (_pick(mesh, of, np.concatenate(out)), np.concatenate(out_f), n_vert + len(i), of,
            np.arange(len(of)) >= len(whole))
