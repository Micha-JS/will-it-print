# Changelog

Newest first. While the version starts with 0, a minor release may change limits, profile
fields or the JSON output; it says so under "Changed".

## 0.4.3 (2026-12-28)

### Changed

- The last line of the text report counts what was found: `=> OK, 2 warnings`. Exit codes
  are the same: warnings alone still give `0`.

### Fixed

- Report card: the advice no longer runs over the row lines, and text that is too long ends
  in `…` instead of stopping mid-sentence.
- Report card: a part with too little on the bed now shows how much, the 25 mm² it should
  have, and a ring at its foot.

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
