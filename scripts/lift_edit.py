"""Find a function in a module, check what moving a block does to its closures, and insert new module-level code."""

import ast
from typing import List, Set

from lift_analysis import FUNCTIONS, captures, closures_of, free_names, loads_name, scope_stores


def find(tree: ast.AST, dotted: str) -> ast.AST:
    """The function or class reached by following dotted names through direct children."""
    node = tree
    for name in dotted.split('.'):
        matches = [n for n in node.body if isinstance(n, (*FUNCTIONS, ast.ClassDef)) and n.name == name]
        if len(matches) != 1:
            raise SystemExit(f'{name!r} is not defined exactly once in {getattr(node, "name", "the module")}')
        node = matches[0]
    return node


def insert_module_function(lines: List[str], tree: ast.Module, dotted: str, block: str) -> int:
    """Insert a block just above the top-level definition that contains the dotted path. Returns lines added."""
    top = [n for n in tree.body if isinstance(n, (*FUNCTIONS, ast.ClassDef)) and n.name == dotted.split('.')[0]][0]
    first = min([top.lineno] + [d.lineno for d in top.decorator_list])
    added = block.split('\n') + ['', '']
    lines[first - 1 : first - 1] = added
    return len(added)


def check_closures(function: ast.AST, block: List[ast.stmt], tail: List[ast.stmt], not_retained: Set[str]) -> None:
    """Refuse when moving the block would change what an outer closure sees or what the block sees of it.

    In place, a closure defined before the block reads the function's variables at call
    time, so it sees what the block assigned. Moved out, the block assigns its own locals.
    """
    first, last = block[0].lineno, block[-1].end_lineno
    closures = {n: c for n, c in closures_of(function).items() if not first <= c.lineno <= last}
    stores = scope_stores(block)
    reads = free_names(block + tail, set())
    for name, node in closures.items():
        written = {n for d in ast.walk(node) if isinstance(d, ast.Nonlocal) for n in d.names}
        if written & (stores | reads):
            raise SystemExit(
                f'{name} writes {sorted(written & (stores | reads))} through nonlocal and the block uses them'
            )
        rebound = sorted(captures(name, closures) & stores)
        if not rebound:
            continue
        calls = {id(c.func) for c in ast.walk(function) if isinstance(c, ast.Call)}
        handed_on = [
            n.lineno
            for n in ast.walk(function)
            if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) and id(n) not in calls
        ]
        if handed_on and name not in not_retained:
            raise SystemExit(
                f'{name} reads {rebound}, which the block assigns, and is passed as a value at line(s) {handed_on}; '
                f'if nothing keeps it for later, repeat the command with --not-retained {name}'
            )
        for variable in rebound:
            assigned_at = next(i for i, s in enumerate(block) if variable in scope_stores([s]))
            for index, statement in enumerate(block + tail):
                same_plain_assignment = index == assigned_at and isinstance(statement, ast.Assign)
                if index >= assigned_at and not same_plain_assignment and loads_name(statement, name):
                    raise SystemExit(
                        f'the block assigns {variable} and then uses {name} (line {statement.lineno}), which reads it'
                    )
