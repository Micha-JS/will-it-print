"""Reading meshes into one plain form: a triangle soup of shape (n, 3, 3), float64, mm.

STL here, binary and ASCII (3MF in ``threemf``). The normal stored in an STL is ignored:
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
    """A triangle soup. ``tris[i]`` is the i-th triangle's three corners, in mm.

    ``bodies``: per triangle, which of several bodies put together it belongs to (a 3MF
    object made of components); None for a single mesh. ``buried``: per triangle, True where
    it lies inside or against another body, so it is no surface of the printed part (set by
    ``bodies.expose``)."""

    tris: np.ndarray
    bodies: np.ndarray | None = None
    buried: np.ndarray | None = None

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


def checked(mesh: Mesh, path: str | Path) -> Mesh:
    """``mesh``, or a ValueError when there is nothing in it to measure."""
    if not len(mesh):
        raise ValueError(f"{path}: no triangles in it")
    if not np.isfinite(mesh.tris).all():
        raise ValueError(f"{path}: a coordinate is not a number (NaN or infinite)")
    return mesh


def read_stl(path: str | Path) -> Mesh:
    """Read a binary or ASCII STL. ValueError when it is neither, or empty."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * n:          # the size says binary, whatever the header says
            rec = np.frombuffer(data, dtype=_STL_RECORD, count=n, offset=84)
            return checked(Mesh(rec["v"].astype(np.float64)), path)
    head = data[:512].lstrip().lower()
    if head.startswith(b"solid"):
        return checked(Mesh(_parse_ascii(data.decode("ascii", errors="replace"))), path)
    raise ValueError(f"{path}: neither a binary STL (size does not match its facet count) "
                     "nor an ASCII STL")


def _parse_ascii(text: str) -> np.ndarray:
    verts = [line.split()[1:4] for line in text.splitlines()
             if line.lstrip().lower().startswith("vertex")]
    if any(len(v) != 3 for v in verts):
        raise ValueError("ASCII STL: a vertex has fewer than three numbers")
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
    watertightness check is there to find. Corners of different ``bodies`` stay apart: two
    bodies that touch are not one surface.
    """
    # + 0.0 turns -0.0 into 0.0: unique compares rows byte-wise, and the two differ in bytes.
    pts = mesh.tris.reshape(-1, 3).astype(np.float32) + np.float32(0.0)
    if mesh.bodies is not None:
        pts = np.column_stack([pts, np.repeat(mesh.bodies, 3).astype(np.float32)])
    verts, inverse = np.unique(pts, axis=0, return_inverse=True)
    return verts[:, :3].astype(np.float64), inverse.reshape(-1, 3)


FLAT_MM = 1e-4      # a triangle lower than this over its longest edge has no area to speak of


def neighbours(faces: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """``nb[i, k]``: the triangle across edge k (corner k to k+1) of triangle i, or -1
    when that edge is open or shared by more than two triangles.

    A triangle without area (three corners in a line, as many exporters leave behind) is
    looked through: across it comes the triangle on its far side. It has one long edge and
    two short ones along the same line, so from the long one the far side is what lies
    across the longer short one, and from a short one what lies across the long one."""
    across = _across(faces, len(verts))
    t = verts[faces]
    ln = np.linalg.norm(t[:, [1, 2, 0]] - t, axis=2)
    twice = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    flat = twice <= FLAT_MM * ln.max(axis=1)
    cur = across.copy()
    if flat.any():
        order = np.argsort(-ln, axis=1, kind="stable")          # edges, longest first
        for hop in range(9):                                    # flat ones lie in chains
            i, k = np.nonzero((cur >= 0) & flat[cur // 3])
            if not len(i):
                break
            u, came = cur[i, k] // 3, cur[i, k] % 3
            out = np.where(came == order[u, 0], order[u, 1], order[u, 0])
            cur[i, k] = across[u, out] if hop < 8 else -1
    nb = np.where(cur >= 0, cur // 3, -1)
    return np.where(nb == np.arange(len(nb))[:, None], -1, nb)


def _across(faces: np.ndarray, n_vert: int) -> np.ndarray:
    """``out[i, k]``: triangle * 3 + edge of what shares edge k of triangle i, or -1.
    Triangles with two corners the same have no edges worth counting."""
    m = len(faces)
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()    # row i*3+k: corner k of tri i
    same = (faces == faces[:, [1, 2, 0]]).any(axis=1)
    rows = np.flatnonzero(np.repeat(~same, 3))
    out = np.full(3 * m, -1)
    key = np.minimum(a, b)[rows].astype(np.int64) * n_vert + np.maximum(a, b)[rows]
    _, inv, count = np.unique(key, return_inverse=True, return_counts=True)
    order = rows[np.argsort(inv.ravel(), kind="stable")]
    starts = np.concatenate([[0], np.cumsum(count)[:-1]])
    pair = starts[count == 2]
    r1, r2 = order[pair], order[pair + 1]
    out[r1], out[r2] = r2, r1
    return out.reshape(m, 3)


def read_parts(path: str | Path) -> list[tuple[str, Mesh]]:
    """``[(name, mesh), ...]`` from an STL (one part, named after the file) or a 3MF (one
    per printed object, as placed on the plate)."""
    p = Path(path)
    with open(p, "rb") as fh:
        zipped = fh.read(4) == b"PK\x03\x04"
    if zipped or p.suffix.lower() == ".3mf":
        from .threemf import read_3mf
        return read_3mf(p)
    return [(p.name, read_stl(p))]
