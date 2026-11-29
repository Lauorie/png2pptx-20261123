"""The shape branch's entry script and the modules split off it, which are copied as one."""

from pathlib import Path
from typing import List


def shape_entry_files(project: Path) -> List[Path]:
    """run_shapes.py and its run_shapes_*.py modules in a project root, sorted by name."""
    return sorted(project.glob("run_shapes.py")) + sorted(project.glob("run_shapes_*.py"))
