"""3MF: the zip a slicer saves, read into one mesh per printed part, as placed.

A 3MF is a zip holding XML. The root model (named in ``_rels/.rels``, normally
``3D/3dmodel.model``) lists ``<object>``s and a ``<build>`` of the items that are printed.
An object is either a ``<mesh>`` (vertices and triangles by index) or a list of
``<component>``s, each another object under a transform. Bambu Studio and Orca keep every
object's mesh in a file of its own (``3D/Objects/object_1.model``) and point to it with
the production extension's ``p:path``. Every transform on the way down is applied, so a
part comes out the way it lies on the plate. Which component a triangle came from is kept
(``Mesh.bodies``): components may touch or overlap, the slicer prints them as one.

Read: every build item whose object is a printed model (``type="model"``, the default)
and that is not switched off (``printable="0"``, as Bambu Studio writes it). Supports and
other helper objects are left out, and so are the parts Bambu Studio / Orca mark in
``Metadata/model_settings.config`` as modifiers, negative volumes or support blockers.
Units are turned into mm. A mirroring transform reverses the winding, so triangles are
turned back to face out.
Ignored: colours, materials, slicer settings, beam lattices, slices.
"""
from __future__ import annotations

import posixpath
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .mesh import Mesh, checked

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
UNIT_MM = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4,
           "foot": 304.8, "meter": 1000.0}
MAX_DEPTH = 32          # components nested deeper than this are taken for a loop


@dataclass
class _Object:
    name: str | None
    kind: str
    tris: np.ndarray | None                     # (n, 3, 3) in the file's units -> mm
    components: list[tuple[str, str, np.ndarray]] = field(default_factory=list)
    # (model path, object id, 4x4 transform)


def read_3mf(path: str | Path) -> list[tuple[str, Mesh]]:
    """``[(name, mesh), ...]``: one per printed build item, in mm, transforms applied.
    ValueError when the file is damaged or places nothing."""
    try:
        return _read(path)
    except (zlib.error, zipfile.BadZipFile, ET.ParseError, EOFError, RuntimeError, KeyError,
            TypeError) as e:
        # RuntimeError: an encrypted zip; TypeError: a number missing in the XML
        raise ValueError(f"{path}: damaged 3MF ({type(e).__name__}: {e})") from e


def _read(path: str | Path) -> list[tuple[str, Mesh]]:
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        root = _root_model(z, names)
        cache: dict[str, tuple[dict[str, _Object], float]] = {}

        def objects(model: str) -> dict[str, _Object]:
            if model not in cache:
                member = model.lstrip("/")
                if member not in names:
                    raise ValueError(f"{path}: the 3MF points to {model}, which is not in it")
                cache[model] = _parse_model(z.read(member), model)
            return cache[model][0]

        objects(root)
        scale = cache[root][1]
        names_cfg, skip_cfg = _bambu_config(z, names)
        doc = ET.fromstring(z.read(root.lstrip("/")))
        build = doc.find(f"{{{CORE}}}build")
        if build is None:
            raise ValueError(f"{path}: no <build> in {root}: nothing is placed to print")
        parts: list[tuple[str, Mesh]] = []
        seen: dict[str, int] = {}
        for item in build.findall(f"{{{CORE}}}item"):
            model = item.get(f"{{{PROD}}}path") or root
            oid = item.get("objectid")
            obj = objects(model).get(oid)
            if obj is None:
                raise ValueError(f"{path}: build item points to object {oid}, not in {model}")
            if obj.kind != "model" or item.get("printable") == "0":
                continue
            skip = {(p, part) for p, part in _parts_of(obj, skip_cfg.get(oid, set()))}
            pieces = _flatten(obj, model, _transform(item.get("transform"), scale), objects, 0,
                              skip)
            if not pieces:
                continue
            bodies = (np.repeat(np.arange(len(pieces)), [len(t) for t in pieces])
                      if len(pieces) > 1 else None)
            name = obj.name or names_cfg.get(oid) or f"object {oid}"
            seen[name] = seen.get(name, 0) + 1
            if seen[name] > 1:
                name = f"{name} ({seen[name]})"
            parts.append((name, checked(Mesh(np.concatenate(pieces), bodies), path)))
    if not parts:
        raise ValueError(f"{path}: the 3MF places no printable object")
    return parts


def write_3mf(parts: list[tuple[str, Mesh]], path: str | Path) -> None:
    """Write a plain 3MF, one object and build item per part, each mesh written once with
    shared vertices (used by the tests and examples)."""
    from .mesh import weld
    objs, items = [], []
    for k, (name, mesh) in enumerate(parts, start=1):
        verts, faces = weld(mesh)
        vx = "".join(f'<vertex x="{x:.6g}" y="{y:.6g}" z="{z:.6g}"/>' for x, y, z in verts)
        tx = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in faces)
        objs.append(f'<object id="{k}" type="model" name="{_esc(name)}"><mesh>'
                    f"<vertices>{vx}</vertices><triangles>{tx}</triangles></mesh></object>")
        items.append(f'<item objectid="{k}"/>')
    model = (f'<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" '
             f'xmlns="{CORE}"><resources>{"".join(objs)}</resources>'
             f'<build>{"".join(items)}</build></model>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", rels("/3D/3dmodel.model"))
        z.writestr("3D/3dmodel.model", model)


CONTENT_TYPES = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.'
                 'openxmlformats.org/package/2006/content-types"><Default Extension="rels" '
                 'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                 '<Default Extension="model" ContentType="application/vnd.ms-package.'
                 '3dmanufacturing-3dmodel+xml"/></Types>')


def rels(target: str) -> str:
    return (f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{_REL}">'
            f'<Relationship Target="{target}" Id="rel0" Type="{_MODEL_REL}"/></Relationships>')


def _root_model(z: zipfile.ZipFile, names: set[str]) -> str:
    if "_rels/.rels" in names:
        for r in ET.fromstring(z.read("_rels/.rels")).iter(f"{{{_REL}}}Relationship"):
            if r.get("Type") == _MODEL_REL and r.get("Target"):
                return "/" + r.get("Target").lstrip("/")
    if "3D/3dmodel.model" in names:
        return "/3D/3dmodel.model"
    raise ValueError("not a 3MF: no 3D model in the zip")


def _parse_model(data: bytes, model: str) -> tuple[dict[str, _Object], float]:
    doc = ET.fromstring(data)
    if doc.tag != f"{{{CORE}}}model":
        raise ValueError(f"{model}: not a 3MF model (root is <{doc.tag}>)")
    unit = doc.get("unit", "millimeter")
    if unit not in UNIT_MM:
        raise ValueError(f"{model}: unknown unit '{unit}'")
    scale = UNIT_MM[unit]
    out: dict[str, _Object] = {}
    res = doc.find(f"{{{CORE}}}resources")
    for o in (res.findall(f"{{{CORE}}}object") if res is not None else []):
        obj = _Object(name=o.get("name"), kind=o.get("type", "model"), tris=None)
        mesh = o.find(f"{{{CORE}}}mesh")
        if mesh is not None:
            obj.tris = _mesh(mesh, model) * scale
        comps = o.find(f"{{{CORE}}}components")
        for c in (comps.findall(f"{{{CORE}}}component") if comps is not None else []):
            obj.components.append((c.get(f"{{{PROD}}}path") or model, c.get("objectid"),
                                   _transform(c.get("transform"), scale)))
        out[o.get("id")] = obj
    return out, scale


def _mesh(mesh: ET.Element, model: str) -> np.ndarray:
    vs = mesh.find(f"{{{CORE}}}vertices")
    ts = mesh.find(f"{{{CORE}}}triangles")
    if vs is None or ts is None:
        return np.zeros((0, 3, 3))
    v = np.array([(e.get("x"), e.get("y"), e.get("z")) for e in vs], dtype=np.float64)
    f = np.array([(e.get("v1"), e.get("v2"), e.get("v3")) for e in ts], dtype=np.int64)
    if not len(f):
        return np.zeros((0, 3, 3))
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError(f"{model}: a triangle points to a vertex that is not there")
    return v[f]


def _transform(text: str | None, scale: float = 1.0) -> np.ndarray:
    """A 3MF transform ("m00 m01 m02 m10 ... m32", row vectors: p' = p·M) as a 4x4 that
    acts on column vectors. ``scale`` converts its translation into mm."""
    m = np.eye(4)
    if text:
        a = np.array(text.split(), dtype=np.float64)
        if a.size != 12:
            raise ValueError(f"3MF transform needs 12 numbers, got {a.size}")
        a = a.reshape(4, 3)
        m[:3, :3] = a[:3].T
        m[:3, 3] = a[3] * scale
    return m


def _flatten(obj: _Object, model: str, m: np.ndarray, objects, depth: int,
             skip: set[tuple[str, str]]) -> list[np.ndarray]:
    """The triangles of ``obj``, one array per mesh in it."""
    if depth > MAX_DEPTH:
        raise ValueError("3MF components nest too deep (a loop?)")
    out = []
    if obj.tris is not None and len(obj.tris):
        t = obj.tris @ m[:3, :3].T + m[:3, 3]
        if np.linalg.det(m[:3, :3]) < 0:            # a mirror: turn the triangles back
            t = t[:, ::-1]
        out.append(t)
    for path, oid, cm in obj.components:
        sub_model = path if path.startswith("/") else posixpath.join(
            posixpath.dirname(model), path)
        sub = objects(sub_model).get(oid)
        if sub is None:
            raise ValueError(f"3MF component points to object {oid}, not in {sub_model}")
        if sub.kind != "model" or (path, oid) in skip:
            continue
        out += _flatten(sub, sub_model, m @ cm, objects, depth + 1, skip)
    return out


def _bambu_config(z: zipfile.ZipFile, names: set[str]
                  ) -> tuple[dict[str, str], dict[str, set[str]]]:
    """From Bambu Studio's / Orca's ``Metadata/model_settings.config``: object names, and
    per object the ids of its parts that are not printed (modifiers, negative volumes,
    support blockers and enforcers). Both empty when the file is not there."""
    member = "Metadata/model_settings.config"
    if member not in names:
        return {}, {}
    try:
        doc = ET.fromstring(z.read(member))
    except ET.ParseError:
        return {}, {}
    names_out: dict[str, str] = {}
    skip: dict[str, set[str]] = {}
    for o in doc.iter("object"):
        oid = o.get("id")
        for md in o.findall("metadata"):
            if md.get("key") == "name" and md.get("value"):
                names_out[oid] = md.get("value")
        for part in o.findall("part"):
            if part.get("subtype", "normal_part") != "normal_part":
                skip.setdefault(oid, set()).add(part.get("id"))
    return names_out, skip


def _parts_of(obj: _Object, ids: set[str]) -> list[tuple[str, str]]:
    """The components of ``obj`` whose object id is in ``ids``, as (model, id)."""
    return [(p, oid) for p, oid, _ in obj.components if oid in ids]


def _esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
            .replace(">", "&gt;"))
