"""Every `from <project module> import name` names something that module really has.

Most of the shape and text branches only run inside a job, with models attached, so a name that a
refactor dropped from a module can pass every unit test and fail hours into a run. This checks the
imports statically: the target module is found on disk and must bind the name at its top level.
"""

import ast
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Set

PROJECT = Path(__file__).resolve().parents[1]
ROOTS = {"full_recovery": PROJECT / "full_recovery", "png2pptx": PROJECT / "png2pptx"}
ROOTS["shape_integration"] = PROJECT / "src/shape_integration"
CHECKED = ("full_recovery/", "png2pptx/", "src/shape_integration/", "run_shapes")


def top_level_names(path: Path, seen: Optional[Set[Path]] = None) -> Optional[Set[str]]:
    """Names a module binds at top level; None when it star-imports something that cannot be followed."""
    seen = seen or set()
    if path in seen:
        return set()
    seen.add(path)
    names: Set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.Import):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if any(a.name == "*" for a in node.names):
                target = resolve(path, node.level, node.module)
                inner = top_level_names(target, seen) if target else None
                if inner is None:
                    return None
                names |= inner
            names.update(a.asname or a.name for a in node.names)
    return names


def resolve(source: Path, level: int, module: Optional[str]) -> Optional[Path]:
    """The file a `from` import of a project module refers to, or None for anything else."""
    parts = (module or "").split(".") if module else []
    if level:
        base = source.parent
        for _ in range(level - 1):
            base = base.parent
    elif parts and parts[0] in ROOTS:
        # Two packages are called shape_integration (the text backend has its own); outside src/ the name is ambiguous.
        if parts[0] == "shape_integration" and ROOTS["shape_integration"] not in source.parents:
            return None
        base, parts = ROOTS[parts[0]], parts[1:]
    else:
        return None
    target = base.joinpath(*parts)
    if target.with_suffix(".py").is_file():
        return target.with_suffix(".py")
    if (target / "__init__.py").is_file():
        return target / "__init__.py"
    return None


def test_names_imported_from_project_modules_exist() -> None:
    listed = subprocess.run(["git", "ls-files", "*.py"], cwd=PROJECT, capture_output=True, text=True, check=True)
    cache: Dict[Path, Optional[Set[str]]] = {}
    broken: List[str] = []
    for relative in listed.stdout.split():
        if not relative.startswith(CHECKED):
            continue
        source = PROJECT / relative
        for node in ast.walk(ast.parse(source.read_text())):
            if not isinstance(node, ast.ImportFrom):
                continue
            target = resolve(source, node.level, node.module)
            if target is None:
                continue
            if target not in cache:
                cache[target] = top_level_names(target)
            names = cache[target]
            for alias in node.names:
                if alias.name == "*" or names is None or alias.name in names:
                    continue
                if target.name == "__init__.py" and resolve(target, 1, alias.name):
                    continue
                broken.append(f"{relative}:{node.lineno} imports {alias.name} from {target.relative_to(PROJECT)}")
    assert not broken, "\n".join(broken)
