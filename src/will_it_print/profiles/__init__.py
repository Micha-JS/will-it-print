"""Printer and material profiles: the limits a part is judged against."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    name: str
    printer: str
    material: str
    nozzle_mm: float
    line_width_mm: float
    min_wall_mm: float
    recommended_wall_mm: float
    layer_height_mm: float
    min_skin_mm: float
    recommended_skin_mm: float
    max_overhang_deg: float
    bridge_max_mm: float
    build_volume_mm: tuple[float, ...]
    min_overhang_mm2: float = 2.0     # smaller overhang spots are listed, not warned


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
    for kind in ("wall", "skin"):
        if raw[f"min_{kind}_mm"] > raw[f"recommended_{kind}_mm"]:
            raise ValueError(f"profile {raw['name']}: min_{kind}_mm is above "
                             f"recommended_{kind}_mm")
    return Profile(**raw)
