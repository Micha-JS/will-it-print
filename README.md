# Will it print? 🖨️

**FDM lint for 3D-print meshes.** Point it at an STL or a 3MF and find out — before you slice, before
you wait four hours, before the print fails — whether the part is watertight, whether its
walls are thick enough to extrude, and where it hangs out over thin air.

**Alpha.** The tests check that it measures geometry correctly. Not every limit is proven on
real prints yet; [the table below](#what-the-part-is-for) says where the numbers come from.

```console
$ will-it-print demo_pot_thin.stl --profile p1s-petg --use watertight
demo_pot_thin.stl  (p1s-petg: Bambu Lab P1S, PETG)
  1792 triangles, volume 33.2 cm³
  ✓ Closed               yes (open 0, overshared 0, flipped 0, shells 1)
  ✗ Walls                watertight needs 3 lines; thinnest 0.92 mm; lines held by area 2: 45%, ≥3: 55%
      ✗ thinnest wall 0.92 mm = 2 line(s) at (-39.3 × 7.4 × 3.0); watertight needs 3 lines (under 1.19 mm fails): 14625.8 mm² of surface is that thin
  ✓ Floors & roofs       watertight needs 5 layers; thinnest 2.00 mm; layers held by area ≥5: 100%
  ✓ Fine details         thinnest tip 0.92 mm
  ! Overhangs & bridges  <=45° 92.1%  45-55° 0.0%  >55° 7.9%; 1 spot(s) to fix
      ! spot 1: 1342 mm² steeper than 45° at (-33.7 × -36.0 × 56.5), steepest 69°: leans out at 69°, 4.0 mm: make it 45° or steeper, or a 45° chamfer under it
  ✓ Plate                104.0 × 104.0 × 60.0 mm, 5025 mm² on the bed
  => FAIL, 1 error, 1 warning
```

With `--png` it draws a report card: the part in grey, and only what needs fixing in colour,
circled and numbered — **red** must be fixed, **amber** should be. The table beside it says
what was measured, the limit, and what to do.

The report is sorted into **groups**, one question each: Closed, Walls, Floors & roofs,
Fine details, Overhangs & bridges, Plate. Each gets ✓ (fine), ! (should fix) or ✗ (must fix)
with its numbers, its findings below it; the card shows them as a row of coloured chips and
`--json` under `groups`.

![Report card of a demo pot: the thin wall circled in red, the lip in amber](https://raw.githubusercontent.com/Micha-JS/will-it-print/main/docs/demo.png)

### What it finds, and what to do

![Six small parts, each with one problem circled: ledge, steep overhang, round hole lying flat, rounded bottom edge, long bridge, thin wall](https://raw.githubusercontent.com/Micha-JS/will-it-print/main/docs/gallery.png)

## Install

```bash
uv tool install "will-it-print[plot]"     # as a command, with uv
pip install "will-it-print[plot]"         # or into an environment, with pip
# or straight from GitHub:
pip install "will-it-print[plot] @ git+https://github.com/Micha-JS/will-it-print"
```

Python 3.11 or newer. The checks need only `numpy` and `scipy`; `[plot]` adds `matplotlib`
for the report card. What changed between versions is in the
[changelog](https://github.com/Micha-JS/will-it-print/blob/main/CHANGELOG.md).

## Use it

```bash
will-it-print part.stl                             # check against a cautious default
will-it-print plate.3mf                           # a slicer project: each part as placed
will-it-print part.stl --profile p1s-petg          # a built-in profile ...
will-it-print part.stl --profile my-printer.toml   # ... or your own
will-it-print pot.stl --use watertight,load        # what it is for: decor, watertight, load
will-it-print part.stl --profile p1s-petg --slice  # and slice it in Bambu Studio (installed)
will-it-print part.stl --png part.png              # draw the report card
will-it-print *.stl --json                         # for scripts and CI
will-it-print part.stl --no-turn                   # don't try the other sides
```

A **3MF** is checked part by part, each the way it lies on the plate. From Bambu Studio and
Orca, modifiers, negative volumes and parts switched off are left out (tested with a file
saved by Bambu Studio 2.8). Other slicers' modifiers are not told apart yet.

It exits with `0` when there is no error, `1` when there is one (so it can stop a CI job or
an export script), and `2` when a file or flag can't be read, the card can't be drawn or
Bambu Studio doesn't run. Warnings alone give `0`. With several files, the readable ones are
still reported.

From Python:

```python
from will_it_print import read_parts, lint, profiles

for name, mesh in read_parts("plate.3mf"):        # an STL gives one part
    report = lint(mesh, profiles.load("p1s-petg"))
    if not report.ok:
        for f in report.findings:
            print(name, f.severity, f.check, f.message)
```

## What it checks

| Check | Question | How |
|---|---|---|
| **Watertight** | Will the slicer have to guess? | Every edge shared by exactly two triangles running opposite ways; open edges, internal walls, flipped triangles, bodies turned inside out and sheets without thickness are errors. The components of a 3MF object are checked one by one; where they touch or overlap they are measured as the one part the slicer prints. |
| **Wall** | Is there enough to extrude? | Wherever two surfaces face each other across material with nearly parallel faces, their distance — exact on the mesh, not vertex to vertex. Judged in **line widths**. A speck under 0.5 mm² (where a groove runs out against a wall, say) is only mentioned. |
| **Floor / roof** | Enough layers? | The same, for surfaces lying flat. Judged in **layer heights**. |
| **Slender** | Will it wobble or buckle? | Horizontal sections every 0.5 mm, each island's stiffness as an equivalent thickness (a fin: its thickness; a pin: 0.87 × its diameter; a pot: about its diameter, so a pot wall never counts). A pillar or fin with more than **10 times** its thickness standing free above it is a warning; a cone, thin only at its tip, is not. With `--use load`, plates off the bed spanning more than **50 times** their thickness are too. Both numbers are proposals, not measured, and live in the profile (`slender_ratio`, `sag_ratio`). |
| **Edges** | Just a sharp tip? | Knife edges and chamfer tips always run out to zero. They are listed, never failed: the slicer prints them down to one line. A pin or rib with parallel sides under the narrowest line is a wall, not an edge. |
| **Overhang** | Does it need support? | Down-facing area by angle **from vertical** (like your slicer), weighted by area, without the face on the bed and without bridges. What is too steep is listed **spot by spot**: area, where, steepest angle, and how far it sticks out from where it is held. Each spot is told by its shape — a ledge, a slope, a round hole lying flat, a rounded edge — and gets the fix that suits it; a spot no steeper than 55°, a hole up to Ø 8 mm or a ledge of two lines prints as is and is only counted, one line per reason. Whatever starts in the air — a peg or a wedge hanging down — is listed however small or steep it is. |
| **Bridges** | Can it span the gap? | A flat ceiling counts as a bridge where a straight line through it lands on a wall at **both** ends. Its span is judged against the profile; a ledge held on one side stays an overhang. |
| **Another side** | Would it print better turned? | When overhangs need fixing, the part is tried upside down and on each of its four sides. A side that leaves at most 70 % to fix, still stands on 25 mm² and fits the printer is suggested (an info line, and a tip on the card). |
| **Size and bed** | Does it fit, will it stick? | Bounding box against the build volume; area touching the bed. A part under 5 mm or ten times the printer's size is probably in the wrong unit, and the report says so. |

How the wall check tells a wall from a hole, a corner or a chamfer is explained at the top of
[`wall.py`](https://github.com/Micha-JS/will-it-print/blob/main/src/will_it_print/wall.py); the overhang convention at the top of
[`overhang.py`](https://github.com/Micha-JS/will-it-print/blob/main/src/will_it_print/overhang.py); how a bridge is told from a ledge at the top
of [`bridge.py`](https://github.com/Micha-JS/will-it-print/blob/main/src/will_it_print/bridge.py).

## Profiles

A profile is a few numbers in a TOML file. Two come built in:

| | `generic-fdm-0.4` | `p1s-petg` |
|---|---|---|
| line width / layer height | 0.42 / 0.2 mm | 0.44 / 0.2 mm |
| narrowest line the slicer lays | 0.30 mm | 0.30 mm |
| max overhang | 45° | 45° |
| max bridge | 30 mm | 58 mm |
| overhang spots smaller than this are only listed | 2 mm² | 2 mm² |
| build volume | not checked | 256 × 256 × 256 mm |

Copy one from [`src/will_it_print/profiles/`](https://github.com/Micha-JS/will-it-print/tree/main/src/will_it_print/profiles), change the numbers
to your printer and material, and pass the file with `--profile`.

### What the part is for

Walls are judged in **lines** side by side, floors and roofs in **layers** stacked. How many
a part needs depends on what it is for; pass it with `--use` (several with commas, the
strictest wins; German works too: `deko`, `wasser`, `tragen`):

| `--use` | walls | floors / roofs | where the numbers come from |
|---|---|---|---|
| `decor` (default) | 2 lines | 3 layers | Bambu Studio's defaults |
| `watertight` | 3 lines | 5 layers | P1S profile: 3 lines held water in the author's test of a smooth wall; 5 layers is the author's print profile, **not tested** for tightness |
| `load` | 4 lines | 6 layers | **a proposal**, not backed by a load test |

A wall thinner than its lines at full width is a warning; one that cannot hold them even
with each line squeezed by a tenth is an error (P1S, watertight: under 1.32 mm a warning,
under 1.19 mm an error). A floor one layer short is a warning, two short an error. Under
0.30 mm (Bambu: a line is 0.75–1.5 × the nozzle) the slicer lays nothing at all. The report
shows how much of the surface holds 0, 1, 2 ... lines. Change the numbers in your copy of
the profile (`[uses.…]`) when your own tests say otherwise.

### Slice it too (`--slice`)

With Bambu Studio installed, `--slice` slices the part twice — without and with support —
using the Bambu Studio presets the profile names (`[slicer]`; `p1s-petg` has the P1S with
PETG Basic at 0.20 mm), or the ones you pick with `--slice-process` / `--slice-filament`
(your own presets work too). A **Slicer** group then gives grams and print time, what
support would add, and anything Bambu Studio warns about ("floating cantilever"). If Bambu
Studio cannot slice the part at all, that is an error; if it does not run at all, the report
comes without the group and the exit code is `2`. Set `WIP_BAMBU` if it is not in its
usual place. The numbers are Bambu's estimate with those presets: good for comparing
parts, not a promise to the minute. How the command line is driven, and its pitfalls, is
written at the top of [`slicer.py`](https://github.com/Micha-JS/will-it-print/blob/main/src/will_it_print/slicer.py).

## What it does not do (yet)

- **Judge strength by print direction.** A part is weaker across its layers than along them.
  It does not work that out, not even with `--use load`.
- **Replace your slicer.** It tells you what to fix before you open it; `--slice` only
  asks Bambu Studio for its numbers.
- **Other formats.** STL (binary and ASCII) and 3MF only. From a 3MF it reads the shapes
  and how they lie on the plate — not colours, materials or the slicer's settings.

## Develop

```bash
uv sync
uv run pytest
uv run python examples/make_demo.py    # rebuild docs/demo.png and docs/gallery.png
```

The test parts are built from numbers alone (`will_it_print.shapes`), so every expected value
is known by construction.

## License

MIT
