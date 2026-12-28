"""Slice with Bambu Studio: grams, print time, what support costs, and what it warns about.

Optional: needs Bambu Studio installed (found in its usual place, or set ``WIP_BAMBU`` to
its executable). The part is sliced twice, without and with support (tree, auto), with the
presets the profile names (``[slicer]``) or ones you pick.

What Bambu Studio's command line needs, learnt the hard way (2.8, 2026-11):

* A preset file must be COMPLETE: Bambu's own presets inherit from others
  (``"inherits"``), and a file passed with ``--load-settings`` is not resolved. Followed up
  here and merged, child over parent.
* ...but it must still name its SYSTEM preset in ``"inherits"`` (and carry another name),
  or Bambu refuses it: "process not compatible with printer".
* The default plate is the Cool Plate, which refuses PETG: the plate type is set from the
  profile.
* It writes ``result.json`` even when a slice fails. No such file means that Bambu Studio
  itself did not get that far (a crash, a wrong ``WIP_BAMBU``): that is a ``SlicerError``,
  not a fault of the part.
* A failed slice says only "Failed slicing the model" (a wall under one line, say).

The time and grams are Bambu's estimate with the presets used, not your own tuned
settings: compare parts with them; don't promise a customer the minute.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .mesh import Mesh, write_stl

TIMEOUT_S = 900


@dataclass
class SliceRun:
    ok: bool
    grams: float = 0.0
    minutes: float = 0.0
    support_minutes: float = 0.0
    warning: str = ""
    error: str = ""
    feature_minutes: dict[str, float] = field(default_factory=dict)


@dataclass
class SliceResult:
    machine: str
    process: str
    filament: str
    plain: SliceRun                 # without support
    supported: SliceRun | None      # with support (None: not asked)

    def to_dict(self) -> dict:
        return asdict(self)


class SlicerError(RuntimeError):
    """Bambu Studio is not there or did not run, or a preset is unknown. Says nothing about
    the part."""


def find_bambu() -> str:
    env = os.environ.get("WIP_BAMBU")
    if env:
        if not Path(env).exists():
            raise SlicerError(f"WIP_BAMBU points to {env}, which is not there")
        return env
    candidates = {
        "Darwin": ["/Applications/BambuStudio.app/Contents/MacOS/BambuStudio"],
        "Windows": [r"C:\Program Files\Bambu Studio\bambu-studio.exe"],
    }.get(platform.system(), [])
    for c in candidates + [shutil.which("bambu-studio") or "", shutil.which("BambuStudio") or ""]:
        if c and Path(c).exists():
            return c
    raise SlicerError("Bambu Studio not found: install it, or set WIP_BAMBU to its executable")


def preset_dir() -> Path:
    env = os.environ.get("WIP_BAMBU_DATA")
    if env:
        return Path(env)
    home = Path.home()
    return {"Darwin": home / "Library/Application Support/BambuStudio",
            "Windows": Path(os.environ.get("APPDATA", home)) / "BambuStudio"}.get(
        platform.system(), home / ".config/BambuStudio")


def _index(data: Path) -> dict[tuple[str, str], tuple[dict, bool]]:
    """(kind, name) -> (preset, is a system preset), from Bambu Studio's data folder."""
    out = {}
    for system, pattern in ((True, "system/*/{k}/*.json"), (False, "user/*/{k}/*.json")):
        for kind in ("machine", "process", "filament"):
            for f in data.glob(pattern.format(k=kind)):
                try:
                    d = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                if isinstance(d, dict) and d.get("name"):
                    out.setdefault((kind, d["name"]), (d, system))
    return out


def flatten(index, kind: str, name: str) -> dict:
    """The preset ``name`` with everything it inherits merged in, ready for the command
    line: complete, named apart, and naming its system ancestor in ``inherits``."""
    if (kind, name) not in index:
        known = sorted(n for k, n in index if k == kind)
        raise SlicerError(f"no {kind} preset {name!r} in Bambu Studio's presets"
                          + (f" (e.g. {', '.join(known[:3])})" if known else ""))
    chain, cur, seen = [], name, set()
    while cur and (kind, cur) in index and cur not in seen:
        seen.add(cur)
        chain.append(index[(kind, cur)])
        cur = chain[-1][0].get("inherits")
    merged: dict = {}
    for d, _ in reversed(chain):
        merged.update(d)
    system = next((d["name"] for d, is_sys in chain if is_sys), name)
    merged.update({"inherits": system, "name": f"{name} (will-it-print)", "from": "User"})
    return merged


def _run(exe: str, stl: Path, files: list[Path], out: Path) -> SliceRun:
    machine, process, filament = files
    cmd = [exe, "--slice", "0", "--load-settings", f"{machine};{process}",
           "--load-filaments", str(filament), "--outputdir", str(out), str(stl)]
    try:
        subprocess.run(cmd, capture_output=True, timeout=TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        raise SlicerError(f"Bambu Studio took more than {TIMEOUT_S} s") from None
    except OSError as e:
        raise SlicerError(f"Bambu Studio did not start: {e}") from e
    try:
        res = json.loads((out / "result.json").read_text())
    except (OSError, ValueError):
        raise SlicerError("Bambu Studio wrote no result: it did not run properly") from None
    return parse_result(res)


def parse_result(res: dict) -> SliceRun:
    """A run from Bambu Studio's ``result.json``."""
    if res.get("return_code", -1) != 0 or not res.get("sliced_plates"):
        return SliceRun(False, error=str(res.get("error_string") or "slicing failed"))
    plate = res["sliced_plates"][0]
    feat = {k: v / 60.0 for k, v in (plate.get("feature_type_times") or {}).items()}
    return SliceRun(True,
                    grams=float(sum(f.get("total_used_g", 0.0)
                                    for f in plate.get("filaments", []))),
                    minutes=float(plate.get("total_predication", 0.0)) / 60.0,
                    support_minutes=sum(v for k, v in feat.items() if "upport" in k),
                    warning=str(plate.get("warning_message") or ""),
                    feature_minutes=feat)


def slice_part(mesh: Mesh, slicer: dict, *, process: str | None = None,
               filament: str | None = None, support: bool = True) -> SliceResult:
    """Slice ``mesh`` as it lies. ``slicer``: the profile's [slicer] table (machine,
    process, filament, plate); ``process``/``filament`` pick other presets by name."""
    exe = find_bambu()
    if not slicer.get("machine"):
        raise SlicerError("this profile names no Bambu Studio presets ([slicer] machine, "
                          "process, filament): use one that does, e.g. p1s-petg")
    index = _index(preset_dir())
    names = {"machine": slicer["machine"], "process": process or slicer["process"],
             "filament": filament or slicer["filament"]}
    presets = {k: flatten(index, k, v) for k, v in names.items()}
    if slicer.get("plate"):
        presets["process"]["curr_bed_type"] = slicer["plate"]
    with tempfile.TemporaryDirectory(prefix="will-it-print-") as tmp:
        tmp = Path(tmp)
        stl = tmp / "part.stl"
        write_stl(mesh, stl)
        runs = []
        for on in ([False, True] if support else [False]):
            p = dict(presets["process"], enable_support="1" if on else "0")
            files = []
            for kind, d in (("machine", presets["machine"]), ("process", p),
                            ("filament", presets["filament"])):
                f = tmp / f"{kind}-{int(on)}.json"
                f.write_text(json.dumps(d))
                files.append(f)
            out = tmp / f"out-{int(on)}"
            out.mkdir()
            try:
                runs.append(_run(exe, stl, files, out))
            except SlicerError as e:
                if not on:
                    raise
                runs.append(SliceRun(False, error=str(e)))      # the first run still counts
    return SliceResult(names["machine"], names["process"], names["filament"], runs[0],
                       runs[1] if support else None)


def duration(minutes: float) -> str:
    h, m = divmod(round(minutes), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def findings(res: SliceResult) -> list[tuple[str, str]]:
    """``[(severity, message), ...]`` for the report's slicer group."""
    out = []
    a, b = res.plain, res.supported
    if not a.ok:
        out.append(("error", f"Bambu Studio could not slice it: {a.error} (it gives no "
                             "reason; often a wall thinner than one line, see the walls)"))
        return out
    out.append(("info", f"{a.grams:.1f} g, {duration(a.minutes)} without support "
                        f"(Bambu Studio: {res.process}, {res.filament})"))
    if a.warning:
        out.append(("warning", "Bambu Studio warns: "
                    + a.warning.replace("object part.stl ", "the part ")))
    if b is not None and b.ok:
        if b.support_minutes > 0.5:
            out.append(("info", f"with support: {b.grams:.1f} g, {duration(b.minutes)} "
                                f"(+{b.grams - a.grams:.1f} g, +{duration(b.minutes - a.minutes)};"
                                f" {duration(b.support_minutes)} of it support)"))
        else:
            out.append(("info", "needs no support: Bambu Studio adds none"))
    elif b is not None:
        out.append(("info", f"with support it did not slice: {b.error}"))
    return out
