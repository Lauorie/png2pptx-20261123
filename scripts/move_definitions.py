#!/usr/bin/env python3
"""Move top-level definitions from one module of a package into another, verbatim.

    python scripts/move_definitions.py PACKAGE_DIR SOURCE DEST "Docstring for a new DEST" name [name ...]

The moved text is not edited. DEST receives the import statements of SOURCE
that the moved code uses; SOURCE re-imports the moved names so every existing
caller keeps working. Refuses when a moved definition uses a name that stays
behind in SOURCE (that would create an import cycle).
"""

import ast
import sys
from pathlib import Path
from typing import Dict, List, Set


def top_level(tree: ast.Module) -> Dict[str, ast.stmt]:
    found: Dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            found[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    found[target.id] = node
    return found


def start_line(node: ast.stmt, lines: List[str]) -> int:
    """First line of a definition, counting its decorators and the comment block directly above it."""
    first = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
    while first > 1 and lines[first - 2].startswith('#'):
        first -= 1
    return first


def main() -> int:
    package, source_name, dest_name, docstring, *names = sys.argv[1:]
    source_path = Path(package) / f'{source_name}.py'
    dest_path = Path(package) / f'{dest_name}.py'
    text = source_path.read_text()
    lines = text.split('\n')
    tree = ast.parse(text)
    defined = top_level(tree)
    missing = [name for name in names if name not in defined]
    if missing:
        raise SystemExit(f'not defined at the top level of {source_name}: {missing}')
    moving = {id(defined[name]): defined[name] for name in names}
    used: Set[str] = set()
    for node in moving.values():
        used |= {x.id for x in ast.walk(node) if isinstance(x, ast.Name)}
        used |= {x.value.id for x in ast.walk(node) if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name)}
    staying = {name for name, node in defined.items() if id(node) not in moving}
    left_behind = sorted(used & staying)
    if left_behind:
        raise SystemExit(f'moved code uses names that stay in {source_name}: {left_behind}')
    imports = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound = {(alias.asname or alias.name).split('.')[0] for alias in node.names}
            if bound & used or '*' in bound:
                imports.append('\n'.join(lines[node.lineno - 1 : node.end_lineno]))
    ordered = sorted(moving.values(), key=lambda node: node.lineno)
    blocks = ['\n'.join(lines[start_line(node, lines) - 1 : node.end_lineno]) for node in ordered]
    for node in reversed(ordered):
        del lines[start_line(node, lines) - 1 : node.end_lineno]
    moved_names = sorted({name for name, node in defined.items() if id(node) in moving})
    reexport = f"from .{dest_name} import {', '.join(moved_names)}  # noqa: F401  older modules import them from here"
    last_import = max(
        (
            node.end_lineno
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            and node.end_lineno < min(start_line(n, text.split(chr(10))) for n in ordered)
        ),
        default=None,
    )
    if last_import is None:
        doc_end = tree.body[0].end_lineno if ast.get_docstring(tree) else 0
        lines.insert(doc_end, '\n' + reexport)
    else:
        lines.insert(last_import, reexport)
    source_path.write_text('\n'.join(lines))
    if dest_path.exists():
        existing = dest_path.read_text().rstrip('\n')
        dest_path.write_text(existing + '\n\n\n' + '\n\n\n'.join(blocks) + '\n')
        print(f'appended to existing {dest_name}; check that it has these imports:', imports)
    else:
        head = f'"""{docstring}"""\n\n' + ('\n'.join(imports) + '\n\n\n' if imports else '\n')
        dest_path.write_text(head + '\n\n\n'.join(blocks) + '\n')
    print(f'moved {moved_names} from {source_name} to {dest_name}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
