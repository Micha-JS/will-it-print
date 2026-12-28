"""Turning a part onto another side, to see whether it prints better that way.

Six poses: as it is, upside down, and on each of its four sides. Each is a rotation by a
multiple of 90°, so a part designed with flat faces on its axes lands on one of them. The
axes are the file's: "on its -Y side" means the face looking along -Y in your CAD program
now lies on the bed. What a pose is worth is judged in ``lint`` (``suggest_pose``).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .mesh import Mesh

# name -> rotation; each one turns the named side to face down (-Z)
POSES: dict[str, np.ndarray] = {
    "as it is": np.eye(3),
    "upside down": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float),
    "on its -Y side": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    "on its +Y side": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),
    "on its -X side": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float),
    "on its +X side": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float),
}


def turn(mesh: Mesh, rotation: np.ndarray) -> Mesh:
    """``mesh`` rotated (a proper rotation keeps the winding) and set down on z = 0."""
    t = mesh.tris @ np.asarray(rotation, float).T
    t[:, :, 2] -= t[:, :, 2].min() if len(t) else 0.0
    return replace(mesh, tris=t)
