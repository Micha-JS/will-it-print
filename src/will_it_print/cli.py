"""will-it-print command line.

    will-it-print part.stl                       # check against the default profile
    will-it-print plate.3mf                      # a slicer project: every part as placed
    will-it-print part.stl --profile p1s-petg    # a built-in profile, or a .toml of your own
    will-it-print part.stl --json                # machine-readable
    will-it-print part.stl --png part.png        # report card (needs will-it-print[plot])
    will-it-print part.stl --slice               # and slice it in Bambu Studio (installed)

Exit code: 0 no errors, 1 at least one error, 2 the file or a flag could not be read.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from . import __version__, profiles
from .lint import ERROR, OK, SKIPPED, WARNING, Report, held_shares, lint, to_fix_spots
from .mesh import read_parts
from .slicer import SlicerError, duration, slice_part

_MARK = {ERROR: "✗", WARNING: "!", "info": "·", OK: "✓", SKIPPED: "-"}


def _summary(r: Report) -> dict[str, str]:
    """The numbers line of each group."""
    m, o, w = r.manifold, r.overhang, r.wall
    out = {"closed": f"{'yes' if m.watertight else 'NO'} (open {m.open_edges}, overshared "
                     f"{m.overshared_edges}, flipped {m.flipped_edges}, shells {m.shells})"}
    if w is not None:
        def _mm(v):
            return f"none under {w.max_mm:.1f} mm" if v is None else f"{v:.2f} mm"
        lim = r.limits
        for key, kind, need, unit in (("walls", "wall", lim.wall_lines, "line"),
                                      ("floors", "skin", lim.floor_layers, "layer")):
            shares = held_shares(w, kind, need)
            total = sum(a for _, a in shares)
            spread = ", ".join(f"{'≥' if n == need else ''}{n}: {100 * a / total:.0f}%"
                               for n, a in shares if a > 0) if total else "none"
            out[key] = (f"{lim.label} needs {need} {unit}s; thinnest {_mm(w.min_mm[kind])}; "
                        f"{unit}s held by area {spread}")
        out["details"] = f"thinnest tip {_mm(w.min_mm['edge'])}"
    else:
        out["walls"] = out["floors"] = out["details"] = "not checked (--no-wall)"
    bands = o.bands_deg
    labels = [f"<={bands[0]:g}°"] + [f"{a:g}-{b:g}°" for a, b in zip(bands, bands[1:])] \
        + [f">{bands[-1]:g}°"]
    share = "  ".join(f"{lab} {100 * a / o.down_area_mm2:.1f}%" if o.down_area_mm2 else f"{lab} -"
                      for lab, a in zip(labels, o.band_area_mm2))
    spots = len(to_fix_spots(o, r.profile)[0])
    over = f"{share}; {spots} spot(s) to fix"
    if o.bridges:
        over += (f"; {len(o.bridges)} bridge(s), longest {o.bridges[0].span_mm:.1f} mm "
                 f"(limit {o.bridge_max_mm:g} mm)")
    out["overhang"] = over
    if r.slice is not None:
        p = r.slice.plain
        out["slicer"] = (f"{p.grams:.1f} g, {duration(p.minutes)} (no support)" if p.ok
                         else "could not slice")
    out["plate"] = (f"{' × '.join(f'{x:.1f}' for x in r.size_mm)} mm, "
                    f"{o.bed_area_mm2:.0f} mm² on the bed")
    return out


def _print(path: str, r: Report) -> None:
    m = r.manifold
    print(f"{path}  ({r.profile.name}: {r.profile.printer}, {r.profile.material})")
    print(f"  {m.triangles} triangles, volume {m.volume_mm3 / 1000:.1f} cm³")
    summary = _summary(r)
    for g in r.groups():
        print(f"  {_MARK[g['status']]} {g['title']:20s} {summary.get(g['key'], '')}")
        for f in g["findings"]:
            print(f"      {_MARK.get(f.severity, '?')} {f.message}")
    print(f"  => {_verdict(r)}")


def _verdict(r: Report) -> str:
    """``OK``, ``OK, 2 warnings`` or ``FAIL, 1 error, 1 warning``: a warning does not fail."""
    out = ["OK" if r.ok else "FAIL"]
    for sev in (ERROR, WARNING):
        n = sum(f.severity == sev for f in r.findings)
        if n:
            out.append(f"{n} {sev}{'s' if n > 1 else ''}")
    return ", ".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="will-it-print", description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.splitlines()[1:]))
    ap.add_argument("files", nargs="+", help="STL or 3MF file(s); a 3MF is checked part by part")
    ap.add_argument("--profile", default="generic-fdm-0.4",
                    help="built-in profile (" + ", ".join(profiles.available())
                    + ") or a .toml file; default generic-fdm-0.4")
    ap.add_argument("--use", metavar="USES",
                    help="what the part is for, sets the wall lines and floor layers it needs: "
                         "decor, watertight, load (or deko, wasser, tragen), several with "
                         "commas; default: the profile's (decor)")
    ap.add_argument("--resolution", type=float, default=1.0,
                    help="wall and bridge checks: longest sample edge in mm "
                         "(smaller = finer, slower)")
    ap.add_argument("--no-wall", action="store_true", help="skip the wall check (fastest)")
    ap.add_argument("--no-turn", action="store_true",
                    help="don't try the part on its other sides")
    ap.add_argument("--slice", action="store_true",
                    help="also slice it with Bambu Studio (installed): grams, print time, what "
                         "support costs and what Bambu warns about; uses the profile's presets")
    ap.add_argument("--slice-process", metavar="NAME",
                    help="--slice with this Bambu Studio process preset (yours or a system one)")
    ap.add_argument("--slice-filament", metavar="NAME",
                    help="--slice with this Bambu Studio filament preset")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    ap.add_argument("--png", metavar="FILE",
                    help="draw a report card: the problems circled on the part (single input; "
                         "a 3MF with several parts gets one card per part, FILE-1.png ...)")
    ap.add_argument("--version", action="version", version=f"will-it-print {__version__}")
    a = ap.parse_args(argv)
    if a.png and len(a.files) != 1:
        ap.error("--png takes a single input file")
    try:
        prof = profiles.load(a.profile)
        prof.limits(a.use)
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"will-it-print: {e}", file=sys.stderr)
        return 2
    worst, out = 0, []
    for path in a.files:
        try:
            parts = read_parts(path)
        except (ValueError, OSError, zipfile.BadZipFile, ET.ParseError) as e:
            print(f"will-it-print: {path}: {e}", file=sys.stderr)
            return 2
        single = len(parts) == 1
        for k, (name, mesh) in enumerate(parts, start=1):
            r = lint(mesh, prof, uses=a.use, wall=not a.no_wall, turn=not a.no_turn,
                     resolution=a.resolution)
            if a.slice:
                try:
                    r.add_slice(slice_part(mesh, prof.slicer, process=a.slice_process,
                                           filament=a.slice_filament))
                except SlicerError as e:
                    print(f"will-it-print: --slice: {e}", file=sys.stderr)
                    return 2
            worst = max(worst, 0 if r.ok else 1)
            label = path if single else f"{path} › {name}"
            if a.json:
                out.append({"file": path, "part": name, **r.to_dict()})
            else:
                _print(label, r)
            if a.png:
                from .plot import card
                png = a.png if single else str(Path(a.png).with_stem(f"{Path(a.png).stem}-{k}"))
                card(mesh, r, png, title=Path(path).name if single
                     else f"{Path(path).name} › {name}")
                if not a.json:
                    print(f"  card -> {png}")
    if a.json:
        print(json.dumps(out if len(out) > 1 else out[0], indent=1))
    return worst


if __name__ == "__main__":
    sys.exit(main())
