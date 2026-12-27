"""Build the demo parts, lint them and draw the README pictures.

    uv run python examples/make_demo.py

Writes docs/demo_pot.stl, docs/demo_pot_thin.stl, docs/demo.png (the report card of the
thin pot) and docs/gallery.png (one small part per problem the checks find). Every part is
made from numbers alone (will_it_print.shapes), no CAD program needed.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from will_it_print import lint, profiles, shapes, write_stl  # noqa: E402
from will_it_print.plot import _SEV, card, draw_part, problems  # noqa: E402

DOCS = Path(__file__).resolve().parent.parent / "docs"

# title (as the card names it), part, view (elev, azim), why it fails, the fix
SCENES = [
    ("Ledge in the air", lambda: shapes.ledge(reach=15, depth=15, height=12), (-25, -60),
     "a flat underside held\non one side only", "45° chamfer under it,\nor a pillar → bridge"),
    ("Overhang too steep", lambda: shapes.extrude([(0, 0), (10, 0), (28, 12), (0, 12)], 15),
     (-25, -75), "leans out more\nthan 45°", "make it 45° or steeper,\nor a chamfer"),
    ("Round hole lying flat", lambda: shapes.holed_block(30, 12, 15, 48), (15, -70),
     "the top of a hole over\nØ 8 mm sags", "teardrop top\n(a 45° point)"),
    ("Rounded bottom edge", lambda: shapes.rounded_foot(20, 6, 15, 16), (-20, -120),
     "a fillet on the bed\ncurls up", "45° chamfer instead"),
    ("Bridge too long", lambda: shapes.bridge_block(span=70, depth=15, height=12), (-25, -60),
     "longer than the profile\nallows (P1S: 58 mm)", "a pillar in the middle,\nor an arch"),
    ("Wall too thin", lambda: shapes.tube(r_out=12, wall=0.8, height=18, segments=64),
     (25, -60), "fewer than the 3 lines\nwatertight needs", "thicken to the\nprofile minimum"),
]


def gallery(path: Path, prof) -> None:
    fig = plt.figure(figsize=(14, 7.6), dpi=110)
    fig.text(0.02, 0.955, "What it finds, and what to do", fontsize=19, fontweight="bold")
    for k, (name, make, (elev, azim), why, fix) in enumerate(SCENES):
        x, y = 0.01 + (k % 3) * 0.33, 0.47 - (k // 3) * 0.45
        mesh = make()
        r = lint(mesh, prof, uses="watertight", resolution=0.5)
        rows = [p for p in problems(mesh, r) if p.title == name][:1]
        if not rows:
            raise SystemExit(f"gallery: '{name}' was not found in its own demo part")
        draw_part(fig, [x - 0.02, y + 0.02, 0.2, 0.36], mesh, r, rows, elev=elev, azim=azim,
                  ring_px=26, badge=0)
        c = _SEV[rows[0].severity] * 0.8
        fig.text(x + 0.17, y + 0.33, name, fontsize=12.5, fontweight="bold", color=c)
        fig.text(x + 0.17, y + 0.285, rows[0].measured, fontsize=10.5, color=c)
        fig.text(x + 0.17, y + 0.19, why, fontsize=10, color="0.35", linespacing=1.3)
        fig.text(x + 0.17, y + 0.08, "→ " + fix.replace("\n", "\n   "), fontsize=10.5,
                 linespacing=1.3)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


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
        r = lint(mesh, prof, uses="watertight", resolution=0.8)
        print(f"{name}: {'OK' if r.ok else 'FAIL'}")
        for f in r.findings:
            print(f"  {f.severity:7s} {f.check:8s} {f.message}")
        if name == "demo_pot_thin":
            card(mesh, r, str(DOCS / "demo.png"), title=f"{name}.stl")
    gallery(DOCS / "gallery.png", prof)


if __name__ == "__main__":
    main()
