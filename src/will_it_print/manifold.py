"""Is the mesh a closed, consistently wound solid? The question a slicer asks first.

A printable mesh has every edge shared by exactly two triangles, and those two triangles
run the edge in opposite directions (consistent winding). Anything else is a hole, a
membrane or a flipped patch, and the slicer has to guess — or repair it silently.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import Mesh, weld


@dataclass(frozen=True)
class ManifoldResult:
    triangles: int
    degenerate: int        # zero-area triangles, or two corners the same
    open_edges: int        # edges with only one triangle: a hole in the surface
    overshared_edges: int  # edges with three or more triangles: an internal wall or a T-joint
    flipped_edges: int     # edges whose two triangles run the same way: inconsistent winding
    shells: int            # separate connected surfaces (an enclosed void counts as one)
    volume_mm3: float      # signed; negative means the whole mesh is inside out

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
        rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
        cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
        graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_vert, n_vert))
        _, label = connected_components(graph, directed=False)
        shells = int(len(np.unique(label[f[:, 0]])))
    else:
        shells = 0

    t = mesh.tris
    volume = float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)
    return ManifoldResult(triangles=len(mesh), degenerate=int(degenerate.sum()),
                          open_edges=open_edges, overshared_edges=overshared,
                          flipped_edges=flipped, shells=shells, volume_mm3=volume)
