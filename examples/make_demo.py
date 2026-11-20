"""Build the demo parts, lint them and draw the README picture.

    uv run python examples/make_demo.py

Writes docs/demo_pot.stl, docs/demo_pot_thin.stl and docs/demo.png. Both pots are made
from numbers alone (will_it_print.shapes), no CAD program needed.
"""
from __future__ import annotations

from pathlib import Path

from will_it_print import lint, profiles, shapes, write_stl
from will_it_print.plot import heatmaps

DOCS = Path(__file__).resolve().parent.parent / "docs"


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    prof = profiles.load("p1s-petg")
    parts = {
        # a sound pot: 1.6 mm wall, a lip that leans out gently
        "demo_pot": shapes.pot(wall=1.6),
        # the same pot made too thin, with a wide lip that hangs out over air
        "demo_pot_thin": shapes.pot(wall=0.9, lip=4.0),
    }
    for name, mesh in parts.items():
        write_stl(mesh, DOCS / f"{name}.stl")
        r = lint(mesh, prof, resolution=0.8)
        print(f"{name}: {'OK' if r.ok else 'FAIL'}")
        for f in r.findings:
            print(f"  {f.severity:7s} {f.check:8s} {f.message}")
        if name == "demo_pot_thin":
            heatmaps(mesh, r, str(DOCS / "demo.png"), elev=-20.0)


if __name__ == "__main__":
    main()
