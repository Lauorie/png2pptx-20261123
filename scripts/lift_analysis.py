"""What a block of Python reads, binds and captures: the questions scripts/lift.py asks before moving code."""

import ast
from typing import List, Set, Tuple


FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def own_nodes(function: ast.AST) -> List[ast.AST]:
    """Nodes of a function's own scope: nested functions, lambdas and classes are entered only by name."""
    found: List[ast.AST] = []
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        found.append(node)
        if isinstance(node, (*FUNCTIONS, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return found


def parameters(function: ast.AST) -> Set[str]:
    args = function.args
    names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    names |= {a.arg for a in (args.vararg, args.kwarg) if a}
    return names


def bound_in(function: ast.AST) -> Set[str]:
    """Names a function binds in its own scope."""
    names = parameters(function) if isinstance(function, FUNCTIONS) else set()
    for node in own_nodes(function):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.alias):
            names.add((node.asname or node.name).split('.')[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def free_names(nodes: List[ast.AST], already_bound: Set[str]) -> Set[str]:
    """Names read by the statements, in any nested scope, that the statements do not bind themselves."""
    loaded: Set[str] = set()

    def visit(node: ast.AST, local: Set[str]) -> None:
        if isinstance(node, (*FUNCTIONS, ast.Lambda)):
            inner = local | parameters(node) | (bound_in(node) if isinstance(node, FUNCTIONS) else set())
            defaults = node.args.defaults + [d for d in node.args.kw_defaults if d]
            for default in defaults:
                visit(default, local)
            for child in node.body if isinstance(node, FUNCTIONS) else [node.body]:
                visit(child, inner)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            inner = local | {n.id for g in node.generators for n in ast.walk(g.target) if isinstance(n, ast.Name)}
            for child in ast.iter_child_nodes(node):
                visit(child, inner)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in local:
            loaded.add(node.id)
        for child in ast.iter_child_nodes(node):
            visit(child, local)

    for node in nodes:
        visit(node, already_bound)
    return loaded


def stores_with_lines(function: ast.AST) -> List[Tuple[str, int]]:
    rows = [(a, function.lineno) for a in parameters(function)]
    for node in own_nodes(function):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            rows.append((node.id, node.lineno))
        elif isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            rows.append((node.name, node.lineno))
        elif isinstance(node, ast.alias):
            rows.append(((node.asname or node.name).split('.')[0], node.lineno))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            rows.append((node.name, node.lineno))
    return rows


def enclosing_locals(tree: ast.AST, dotted: str) -> Set[str]:
    """Names bound by every function on the path, outermost first; these are what a nested block can capture."""
    names: Set[str] = set()
    node = tree
    for name in dotted.split('.'):
        node = [n for n in node.body if isinstance(n, (*FUNCTIONS, ast.ClassDef)) and n.name == name][0]
        if isinstance(node, FUNCTIONS):
            names |= bound_in(node)
    return names


def closures_of(function: ast.AST) -> dict:
    """Named nested functions and named lambdas of a function's own scope."""
    found = {}
    for node in own_nodes(function):
        if isinstance(node, FUNCTIONS):
            found[node.name] = node
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                found[node.targets[0].id] = node.value
    return found


def captures(name: str, closures: dict, seen: Set[str] = frozenset()) -> Set[str]:
    """Outer names a closure reads, directly or through other closures it uses."""
    node = closures[name]
    if isinstance(node, ast.Lambda):
        free = free_names([node.body], parameters(node))
    else:
        free = free_names(node.body, parameters(node) | bound_in(node))
    for other in free & set(closures) - set(seen) - {name}:
        free = free | captures(other, closures, set(seen) | {name})
    return free


def scope_stores(statements: List[ast.stmt]) -> Set[str]:
    """Names the statements bind in the scope they run in."""
    return bound_in(ast.Module(body=list(statements), type_ignores=[]))


def loads_name(node: ast.AST, name: str) -> bool:
    return any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == name for n in ast.walk(node))


READ = 'read'


ASSIGNED = 'assigned'


UNTOUCHED = 'untouched'


def reads(node: ast.AST, name: str) -> bool:
    """Whether evaluating the node can read the name from the scope the node runs in."""
    return name in free_names([node], set())


def binds(node: ast.AST, name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store) for n in ast.walk(node))


def first_use(statements: List[ast.stmt], name: str) -> str:
    """What the statements do with a name that is unassigned when they start.

    READ: some path may read it first. ASSIGNED: every path that runs past the
    statements has assigned it, and none read it first. UNTOUCHED: neither is certain.
    Anything not understood counts as READ.
    """
    for statement in statements:
        state = first_use_in(statement, name)
        if state != UNTOUCHED:
            return state
    return UNTOUCHED


def first_use_in(statement: ast.stmt, name: str) -> str:
    if isinstance(statement, ast.If):
        if reads(statement.test, name):
            return READ
        states = {first_use(statement.body, name), first_use(statement.orelse, name)}
        return READ if READ in states else ASSIGNED if states == {ASSIGNED} else UNTOUCHED
    if isinstance(statement, (ast.For, ast.AsyncFor)):
        if reads(statement.iter, name):
            return READ
        inside = ASSIGNED if binds(statement.target, name) else first_use(statement.body, name)
        return READ if READ in (inside, first_use(statement.orelse, name)) else UNTOUCHED
    if isinstance(statement, ast.While):
        states = (first_use(statement.body, name), first_use(statement.orelse, name))
        return READ if reads(statement.test, name) or READ in states else UNTOUCHED
    if isinstance(statement, (ast.With, ast.AsyncWith)):
        for item in statement.items:
            if reads(item.context_expr, name):
                return READ
            if item.optional_vars is not None and binds(item.optional_vars, name):
                return ASSIGNED
        return first_use(statement.body, name)
    if isinstance(statement, ast.Try):
        body = first_use(statement.body, name)
        # A handler can run with the body cut short anywhere, so what the body assigned is not certain there.
        # A handler binds its own name on entry and unbinds it on exit.
        rest = [UNTOUCHED if h.name == name else first_use(h.body, name) for h in statement.handlers]
        rest += [first_use(statement.orelse, name), first_use(statement.finalbody, name)]
        if READ in (body, *rest):
            return READ
        return ASSIGNED if rest[-1] == ASSIGNED else UNTOUCHED
    if isinstance(statement, (*FUNCTIONS, ast.ClassDef)):
        if statement.name == name:
            return ASSIGNED
        return READ if reads(statement, name) else UNTOUCHED
    if isinstance(statement, ast.AugAssign):
        return READ if binds(statement.target, name) or reads(statement, name) else UNTOUCHED
    if isinstance(
        statement,
        (
            ast.Assign,
            ast.AnnAssign,
            ast.Expr,
            ast.Return,
            ast.Raise,
            ast.Assert,
            ast.Pass,
            ast.Import,
            ast.ImportFrom,
            ast.Break,
            ast.Continue,
        ),
    ):
        if reads(statement, name):
            return READ
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            bound = {(a.asname or a.name).split('.')[0] for a in statement.names}
            return ASSIGNED if name in bound else UNTOUCHED
        return ASSIGNED if binds(statement, name) else UNTOUCHED
    mentioned = any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(statement))
    return READ if mentioned else UNTOUCHED
