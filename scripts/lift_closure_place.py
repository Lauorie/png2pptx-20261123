"""Where a nested function is defined inside its outer function, and whether binding its captures early is safe there.

A closure reads its captured names when it is called; the partial that replaces it reads them where it is
built. Inside a loop the two agree only if every call happens after the definition within the same pass.
"""

import ast
from typing import List, Optional, Tuple

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
LOOPS = (ast.For, ast.AsyncFor, ast.While)
OTHER_SCOPES = (*FUNCTIONS, ast.Lambda, ast.ClassDef, ast.GeneratorExp)


def definitions_in(
    node: ast.AST, name: str, loops: Tuple[ast.AST, ...] = ()
) -> List[Tuple[ast.AST, Tuple[ast.AST, ...]]]:
    """Each definition of `name` in the scope of `node`, with the loops whose body holds it, innermost last."""
    found: List[Tuple[ast.AST, Tuple[ast.AST, ...]]] = []
    for field, value in ast.iter_fields(node):
        children = value if isinstance(value, list) else [value]
        inside = (*loops, node) if isinstance(node, LOOPS) and field == 'body' else loops
        for child in children:
            if not isinstance(child, ast.AST):
                continue
            if isinstance(child, FUNCTIONS) and child.name == name:
                found.append((child, inside))
            elif not isinstance(child, OTHER_SCOPES):
                found.extend(definitions_in(child, name, inside))
    return found


def definition_of(outer: ast.AST, name: str, outer_path: str) -> Tuple[ast.AST, Tuple[ast.AST, ...]]:
    """The single definition of `name` in `outer` and the loops around it."""
    found = definitions_in(outer, name)
    if len(found) != 1:
        raise SystemExit(f'{name} is not defined exactly once in the scope of {outer_path}')
    return found[0]


def uses_of(
    node: ast.AST, name: str, skip: ast.AST, hidden: bool = False, parent: Optional[ast.AST] = None
) -> List[Tuple[ast.Name, bool, bool]]:
    """Each read of `name` under `node`: the read, whether another scope holds it, whether it is called there."""
    found: List[Tuple[ast.Name, bool, bool]] = []
    if node is skip:
        return found
    if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load):
        found.append((node, hidden, isinstance(parent, ast.Call) and parent.func is node))
    below = hidden or isinstance(node, OTHER_SCOPES)
    for child in ast.iter_child_nodes(node):
        found.extend(uses_of(child, name, skip, below, node))
    return found


def check_called_within_its_pass(outer: ast.AST, inner: ast.AST, loops: Tuple[ast.AST, ...]) -> None:
    """Refuse a closure defined in a loop unless it is only called, after its definition, in the same pass."""
    if not loops:
        return
    last_line = loops[-1].body[-1].end_lineno
    for read, hidden, called in (use for statement in outer.body for use in uses_of(statement, inner.name, inner)):
        where = f'{inner.name} at line {read.lineno}'
        if hidden:
            raise SystemExit(f'{where} is read inside another function, which may run after this pass of the loop')
        if not inner.end_lineno < read.lineno <= last_line:
            raise SystemExit(f'{where} is used outside the pass of the loop that defines it')
        if not called:
            raise SystemExit(f'{where} is handed on as a value and may be called after this pass of the loop')
