"""Is the mesh a closed, consistently wound solid? The question a slicer asks first.

A printable mesh has every edge shared by exactly two triangles, and those two triangles
run the edge in opposite directions (consistent winding). Anything else is a hole, a
membrane or a flipped patch, and the slicer has to guess — or repair it silently.

Each closed shell also has a volume of its own. A shell turned inside out (negative volume)
is right only as the wall of a void, inside another shell; standing free it is a body facing
the wrong way, which the sum of all volumes would hide behind a bigger, sound one. A shell
without volume is a sheet: nothing to print.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import Mesh, weld

SHEET_MM = 1e-3         # a closed shell thinner than this on average has no volume


@dataclass(frozen=True)
class ManifoldResult:
    triangles: int
    degenerate: int        # zero-area triangles, or two corners the same
    open_edges: int        # edges with only one triangle: a hole in the surface
    overshared_edges: int  # edges with three or more triangles: an internal wall or a T-joint
    flipped_edges: int     # edges whose two triangles run the same way: inconsistent winding
    shells: int            # separate connected surfaces (an enclosed void counts as one)
    volume_mm3: float      # signed; negative means the whole mesh is inside out
    inverted_shells: int = 0   # closed shells facing inward that are not a void in another
    sheet_shells: int = 0      # closed shells without thickness

    @property
    def watertight(self) -> bool:
        return self.open_edges == 0 and self.overshared_edges == 0 and self.flipped_edges == 0

    def to_dict(self) -> dict:
        return {**asdict(self), "watertight": self.watertight}


def check_manifold(mesh: Mesh) -> ManifoldResult:
    _, faces = weld(mesh)
    same = ((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2])
            | (faces[:, 2] == faces[:, 0]))
    degenerate = same | (mesh.areas <= 1e-12)
    f = faces[~same]                      # a collapsed triangle has no edges worth counting

    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, inv, count = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    open_edges = int((count == 1).sum())
    overshared = int((count >= 3).sum())
    # On an edge with exactly two triangles the two directed copies must differ; when they
    # are the same, both rows see a directed count of 2, so the edge is counted twice.
    _, dinv, dcount = np.unique(directed, axis=0, return_inverse=True, return_counts=True)
    rows_flipped = (count[inv.ravel()] == 2) & (dcount[dinv.ravel()] == 2)
    flipped = int(rows_flipped.sum()) // 2

    n_vert = int(faces.max()) + 1 if len(faces) else 0
    if len(f):
        shell_of, shells = _labels(f, n_vert)
        inverted, sheets = _shell_volumes(mesh.tris[~same], shell_of, shells)
    else:
        shells = inverted = sheets = 0

    t = mesh.tris
    volume = float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)
    return ManifoldResult(triangles=len(mesh), degenerate=int(degenerate.sum()),
                          open_edges=open_edges, overshared_edges=overshared,
                          flipped_edges=flipped, shells=shells, volume_mm3=volume,
                          inverted_shells=0 if open_edges or flipped else inverted,
                          sheet_shells=0 if open_edges or flipped else sheets)


def shell_labels(mesh: Mesh) -> tuple[np.ndarray, int]:
    """Per triangle the number of its connected surface, and how many there are."""
    verts, faces = weld(mesh)
    return _labels(faces, len(verts))


def _labels(f: np.ndarray, n_vert: int) -> tuple[np.ndarray, int]:
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_vert, n_vert))
    _, label = connected_components(graph, directed=False)
    _, of = np.unique(label[f[:, 0]], return_inverse=True)
    return of.ravel(), int(of.max()) + 1


def _shell_volumes(t: np.ndarray, shell_of: np.ndarray, shells: int) -> tuple[int, int]:
    """How many shells are inside out without being a void, and how many are sheets."""
    t = t - t.reshape(-1, 3).mean(axis=0)               # small numbers, small round-off
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.bincount(shell_of, 0.5 * np.linalg.norm(cr, axis=1), shells)
    vol = np.bincount(shell_of, np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0,
                      shells)
    sheet = 2.0 * np.abs(vol) <= SHEET_MM * area
    backward = np.flatnonzero((vol < 0) & ~sheet)
    if not len(backward):
        return 0, int(sheet.sum())
    lo, hi = np.full((shells, 3), np.inf), np.full((shells, 3), -np.inf)
    np.minimum.at(lo, shell_of, t.min(axis=1))
    np.maximum.at(hi, shell_of, t.max(axis=1))
    order = np.argsort(shell_of, kind="stable")
    cuts = np.searchsorted(shell_of[order], np.arange(shells + 1))
    big = np.linalg.norm(cr, axis=1)
    free = 0
    for s in backward:
        mine = order[cuts[s]:cuts[s + 1]]
        p = t[mine[np.argmax(big[mine])]].mean(axis=0)
        homes = np.flatnonzero((lo <= p).all(axis=1) & (hi >= p).all(axis=1))
        wind = sum(_winding(p, t[order[cuts[h]:cuts[h + 1]]]) for h in homes if h != s)
        free += wind < 0.5
    return int(free), int(sheet.sum())


def _winding(p: np.ndarray, t: np.ndarray) -> float:
    """How often the surface ``t`` goes round ``p``: 1 inside a sound body, 0 outside (the
    solid angles of its triangles, van Oosterom and Strackee)."""
    a, b, c = t[:, 0] - p, t[:, 1] - p, t[:, 2] - p
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    div = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc
           + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb)
    return float(2.0 * np.arctan2(det, div).sum() / (4.0 * np.pi))
