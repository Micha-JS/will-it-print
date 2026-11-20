"""Will it print? — FDM lint: check 3D-print meshes before you slice.

    from will_it_print import read_stl, lint, profiles
    report = lint(read_stl("part.stl"), profiles.load("p1s-petg"))
    print(report.ok, report.findings)
"""
from . import profiles
from .lint import Finding, Report, lint
from .manifold import check_manifold
from .mesh import Mesh, read_stl, write_stl
from .overhang import check_overhang
from .wall import check_wall

__version__ = "0.1.0.dev0"
__all__ = ["Finding", "Mesh", "Report", "check_manifold", "check_overhang", "check_wall",
           "lint", "profiles", "read_stl", "write_stl"]
