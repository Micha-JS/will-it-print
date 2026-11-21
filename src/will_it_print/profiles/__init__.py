"""Printer and material profiles: the limits a part is judged against.

Walls and floors are judged by what the part is FOR (a "use"): decor, watertight, load.
Each use asks for a number of wall LINES (side by side) and floor LAYERS (stacked); a part
with several uses takes the strictest. A wall under its lines at full width is a warning;
one that cannot hold them even with every line squeezed to ``line_squeeze`` of its width
is an error. A floor one layer short is a warning, two short an error: layers come whole.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

# names people type -> the use's name in the profile
USE_ALIASES = {"deko": "decor", "decoration": "decor",
               "wasser": "watertight", "wasserdicht": "watertight", "water": "watertight",
               "tragen": "load", "tragend": "load", "last": "load", "hang": "load"}


@dataclass(frozen=True)
class Use:
    name: str
    wall_lines: int
    floor_layers: int
    note: str = ""              # where the numbers come from


@dataclass(frozen=True)
class Limits:
    """The wall and floor limits for one part: from its uses, the strictest of each."""
    uses: tuple[str, ...]
    wall_lines: int
    floor_layers: int
    min_wall_mm: float          # under this: error
    recommended_wall_mm: float  # under this: warning
    min_skin_mm: float
    recommended_skin_mm: float

    @property
    def label(self) -> str:
        return " + ".join(self.uses)


@dataclass(frozen=True)
class Profile:
    name: str
    printer: str
    material: str
    nozzle_mm: float
    line_width_mm: float
    layer_height_mm: float
    max_overhang_deg: float
    bridge_max_mm: float
    build_volume_mm: tuple[float, ...]
    min_overhang_mm2: float = 2.0     # smaller overhang spots are listed, not warned
    min_line_mm: float = 0.30         # narrowest line the slicer lays: under it, nothing
    line_squeeze: float = 0.9         # a line can be laid this much narrower and still hold
    slender_ratio: float = 10.0       # free height : thickness of a pillar or fin (proposal)
    sag_ratio: float = 50.0           # span : thickness of a plate under load (proposal)
    default_use: str = "decor"
    uses: dict[str, Use] = field(default_factory=dict)
    slicer: dict[str, str] = field(default_factory=dict)  # Bambu Studio presets for --slice

    def limits(self, uses: str | list[str] | tuple[str, ...] | None = None) -> Limits:
        """The limits for a part with these uses (names or aliases, a list or "a,b");
        none given: the profile's ``default_use``."""
        if isinstance(uses, str):
            uses = [u for u in uses.split(",") if u.strip()]
        names = [USE_ALIASES.get(u.strip().lower(), u.strip().lower())
                 for u in (uses or [self.default_use])]
        unknown = [u for u in names if u not in self.uses]
        if unknown:
            raise ValueError(f"unknown use {', '.join(unknown)}; this profile knows: "
                             + ", ".join(self.uses))
        lines = max(self.uses[u].wall_lines for u in names)
        layers = max(self.uses[u].floor_layers for u in names)
        lw, h = self.line_width_mm, self.layer_height_mm
        return Limits(uses=tuple(dict.fromkeys(names)), wall_lines=lines, floor_layers=layers,
                      min_wall_mm=round(lines * lw * self.line_squeeze, 3),
                      recommended_wall_mm=round(lines * lw, 3),
                      min_skin_mm=round((layers - 1) * h, 3),
                      recommended_skin_mm=round(layers * h, 3))


def available() -> list[str]:
    return sorted(p.name.removesuffix(".toml") for p in resources.files(__package__).iterdir()
                  if p.name.endswith(".toml"))


def load(name_or_path: str) -> Profile:
    """A built-in profile by name (``p1s-petg``) or a TOML file of your own."""
    path = Path(name_or_path)
    if path.suffix == ".toml" and path.exists():
        raw = tomllib.loads(path.read_text())
    else:
        res = resources.files(__package__) / f"{name_or_path}.toml"
        if not res.is_file():
            raise ValueError(f"unknown profile {name_or_path!r}; built in: "
                             + ", ".join(available()))
        raw = tomllib.loads(res.read_text())
    raw["build_volume_mm"] = tuple(float(x) for x in raw.get("build_volume_mm", []))
    uses = {k: Use(name=k, wall_lines=int(v["wall_lines"]),
                   floor_layers=int(v["floor_layers"]), note=v.get("note", ""))
            for k, v in raw.pop("uses", {}).items()}
    legacy = {k: raw.pop(k) for k in ("min_wall_mm", "recommended_wall_mm", "min_skin_mm",
                                      "recommended_skin_mm") if k in raw}
    if not uses:
        # an older profile file: one use from its recommended wall and floor
        lw, h = raw["line_width_mm"], raw["layer_height_mm"]
        uses["decor"] = Use("decor",
                            max(1, round(legacy.get("recommended_wall_mm", 2 * lw) / lw)),
                            max(2, round(legacy.get("recommended_skin_mm", 4 * h) / h)),
                            "from the profile's recommended wall and floor")
        raw["default_use"] = "decor"
    prof = Profile(**raw, uses=uses)  # [slicer] stays a plain table
    if prof.default_use not in uses:
        raise ValueError(f"profile {prof.name}: default_use {prof.default_use!r} is not "
                         "one of its uses")
    if not 0.5 <= prof.line_squeeze <= 1.0:
        raise ValueError(f"profile {prof.name}: line_squeeze must be 0.5 to 1")
    return prof
