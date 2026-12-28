# Changelog

Newest first. While the version starts with 0, a minor release may change limits, profile
fields or the JSON output; it says so under "Changed".

## 0.4.4 (2026-12-28)

From a second review, of the changes in 0.4.3: 10 findings, each fixed and with a test. 0.4.3
was only released on GitHub; on PyPI this version follows 0.4.2.

### Fixed: verdicts

- Parts made of several bodies: the border between two bodies is worked out exactly instead of
  sampled. On large triangles a ledge of 380 mm² was passed over, and a tip inside another body
  was reported as hanging in the air.
- A body holds another one up only where it has material just below it. A shelf with a strip
  along its free end passed as a bridge. Undersides that carry on in the next body at the same
  height count as one ceiling.
- Crumbs under 0.5 mm² that a CAD program leaves behind, flat or inside out, no longer fail a
  part; they are only mentioned.
- Small studs are judged one by one, not by the sum of their surfaces.
- If only Bambu Studio's run with support fails, `--slice` still shows the numbers without.

### Fixed: speed

- Parts with touching, overlapping or crossing bodies, with many voids, or with walls just over
  3 mm were several times slower in 0.4.3, or did not finish. Most are back to the speed of
  0.4.2; many crossing rods still take longer.

### Changed

- `--json`: new field `crumb_shells` under `manifold`.

## 0.4.3 (2026-12-28)

From a review of the whole code: 21 findings, each fixed and with a test. Limits and profiles
are the same; some parts get another verdict because the old one was wrong.

### Fixed: verdicts

- A thin wall beside a narrow gap (a sleeve in a ring, a print-in-place joint) was missed on a
  fine mesh.
- Pins and low ribs thinner than the narrowest line passed as "sharp edges".
- A body turned inside out was missed beside a bigger, sound one; so were closed sheets
  without thickness.
- 3MF objects made of several components no longer fail where the components touch or overlap.
  The same goes for overlapping bodies in an STL.
- Wedges and small pegs that hang down and start in the air are now reported, and so is what
  sticks out beside a bridge.
- A cone is no longer called a slender pillar.
- A triangle without area at the edge of a bridge no longer turns it into an overhang.
- A part saved in metres, inches or micrometres is recognised instead of passing or filling
  the memory.
- If Bambu Studio itself does not run, `--slice` says so (exit code 2) instead of failing the
  part.

### Fixed: crashes and speed

- Empty or damaged files, coordinates that are not numbers and cards that cannot be drawn end
  with one line and exit code 2. `--resolution` must be at least 0.05 mm.
- Redirected output no longer crashes in an old Windows code page. A `$` in a file name no
  longer breaks the card.
- With several files, one that cannot be read no longer discards the others (`--json` too).
- Parts with many pins and the card of large parts are several times faster.

### Fixed: report card

- The advice no longer runs over the row lines, and text that is too long ends in `…`.
- Too little on the bed gets its numbers and a ring; a thin wall is shown with the limit in mm.

### Changed

- The last line of the text report counts what was found: `=> OK, 2 warnings`. Warnings alone
  still give exit code `0`.
- `--json`: new fields `inverted_shells` and `sheet_shells` under `manifold`, `floating` per
  overhang spot, and the spot kind `tip`.

## 0.4.2 (2026-12-27)

### Changed

- **Much faster on round parts.** Long narrow triangles, which every round wall in an STL is
  made of, are cut across into strips instead of being halved again and again. A sleeve that
  took 49 s takes 2 s, a large insert 11 s instead of 107 s. Verdicts and findings stayed the
  same on 12 real parts with the default use. The thinnest wall is measured at sample points,
  so its value can shift a little at a tiny spot beside an edge (one part: 1.39 mm instead of
  1.27 mm, over about 0.1 mm²).

## 0.4.1 (2026-11-22)

### Fixed

- A wall drawn exactly at a limit meets it. A round wall in an STL is a polygon and measures
  a hair thinner than drawn, so a 1.32 mm wall was warned as "under the 1.32 mm". A thickness
  within 0.01 mm under a limit now counts as meeting it.

## 0.4.0 (2026-11-21)

### Added

- `--use decor`, `watertight` or `load`: what the part is for. Walls are judged in lines,
  floors and roofs in layers.
- The report is sorted into groups, each with ✓, ! or ✗; in the JSON under `groups`.
- Slender pillars and fins are a warning; with `--use load`, wide thin plates are too.
- `--slice`: grams, print time, support cost and warnings from Bambu Studio.

### Changed

- Without `--use`, walls and floors are judged as decor (2 lines, 3 layers). Pass
  `--use watertight` or `--use load` where the older, stricter limits mattered.
- Profiles: `min_wall_mm`, `recommended_wall_mm`, `min_skin_mm` and `recommended_skin_mm` give
  way to `[uses.*]` tables. Older profile files still load.

## 0.3.0 (2026-11-21)

### Added

- 3MF: every printed part is checked as it lies on the plate, including projects from Bambu
  Studio and Orca.

### Changed

- Overhangs at most 10° past the limit are counted, not listed.
- A thin speck under 0.5 mm² is mentioned, not failed.
- The bridge search is much faster on big ceilings (slowest part: 74 s instead of 3563 s).

## 0.2.0 (2026-11-20)

### Added

- Bridges: a flat ceiling held at both ends is judged by its span, not as an overhang.
- Overhangs are listed spot by spot, each with a fix that suits its shape.
- Another side to print on is suggested when it leaves less to fix.

### Changed

- `--png` draws a report card; `plot.heatmaps` is gone.
- JSON: `overhang.islands`, `overhang.bridges` and `pose` are new,
  `overhang.steep_zone_z_mm` is gone.

## 0.1.0 (2026-11-20)

First version: watertightness, wall thickness and overhangs of STL files.
