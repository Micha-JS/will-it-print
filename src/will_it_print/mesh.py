"""Reading meshes into one plain form: a triangle soup of shape (n, 3, 3), float64, mm.

STL is the only format in v0.1, binary and ASCII. The normal stored in an STL is ignored:
it is unreliable in files found in the wild, and the winding (counter-clockwise seen from
outside) gives it to us anyway.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

_STL_RECORD = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])


@dataclass(frozen=True, eq=False)
class Mesh:
    """A triangle soup. ``tris[i]`` is the i-th triangle's three corners, in mm."""

    tris: np.ndarray

    def __post_init__(self) -> None:
        t = np.asarray(self.tris, dtype=np.float64)
        if t.ndim != 3 or t.shape[1:] != (3, 3):
            raise ValueError(f"expected triangles of shape (n, 3, 3), got {t.shape}")
        object.__setattr__(self, "tris", t)

    def __len__(self) -> int:
        return len(self.tris)

    @cached_property
    def cross(self) -> np.ndarray:
        """Un-normalised face normals; their length is twice the triangle's area."""
        t = self.tris
        return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

    @cached_property
    def areas(self) -> np.ndarray:
        return 0.5 * np.linalg.norm(self.cross, axis=1)

    @cached_property
    def normals(self) -> np.ndarray:
        """Unit face normals from the winding; a degenerate triangle gets (0, 0, 0)."""
        c = self.cross
        n = np.linalg.norm(c, axis=1, keepdims=True)
        return np.divide(c, n, out=np.zeros_like(c), where=n > 0)

    @cached_property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        pts = self.tris.reshape(-1, 3)
        return pts.min(axis=0), pts.max(axis=0)


def read_stl(path: str | Path) -> Mesh:
    """Read a binary or ASCII STL."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * n:          # the size says binary, whatever the header says
            rec = np.frombuffer(data, dtype=_STL_RECORD, count=n, offset=84)
            return Mesh(rec["v"].astype(np.float64))
    head = data[:512].lstrip().lower()
    if head.startswith(b"solid"):
        return Mesh(_parse_ascii(data.decode("ascii", errors="replace")))
    raise ValueError(f"{path}: neither a binary STL (size does not match its facet count) "
                     "nor an ASCII STL")


def _parse_ascii(text: str) -> np.ndarray:
    verts = [line.split()[1:4] for line in text.splitlines()
             if line.lstrip().lower().startswith("vertex")]
    if len(verts) % 3:
        raise ValueError("ASCII STL: the number of vertices is not a multiple of three")
    # Round through float32 like a binary STL, so welding treats both the same.
    return np.asarray(verts, dtype=np.float32).astype(np.float64).reshape(-1, 3, 3)


def write_stl(mesh: Mesh, path: str | Path) -> None:
    """Write a binary STL (used by the examples and tests)."""
    rec = np.zeros(len(mesh), dtype=_STL_RECORD)
    rec["normal"] = mesh.normals
    rec["v"] = mesh.tris
    with open(path, "wb") as fh:
        fh.write(b"will-it-print".ljust(80, b" "))
        fh.write(struct.pack("<I", len(mesh)))
        fh.write(rec.tobytes())


def weld(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Shared vertices and faces, ``(vertices (m, 3), faces (n, 3) int)``.

    Corners are merged when they are EXACTLY equal after rounding to float32, which is how
    an STL stores them: a well-formed export writes a shared corner as the same bytes every
    time. No tolerance on purpose: snapping corners together would hide the very gaps the
    watertightness check is there to find.
    """
    # + 0.0 turns -0.0 into 0.0: unique compares rows byte-wise, and the two differ in bytes.
    pts = mesh.tris.reshape(-1, 3).astype(np.float32) + np.float32(0.0)
    verts, inverse = np.unique(pts, axis=0, return_inverse=True)
    return verts.astype(np.float64), inverse.reshape(-1, 3)
