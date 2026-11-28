#!/usr/bin/env python3
"""Take a long function apart without editing a line of its body.

    python scripts/lift.py closure FILE OUTER INNER NEW_NAME
        Turn the function INNER nested directly in OUTER into a module-level
        function NEW_NAME. Every variable of OUTER it read implicitly becomes
        a keyword argument of the same name; OUTER binds them with
        functools.partial where the nested definition used to be.

    python scripts/lift.py branch FILE FUNCTION LINE NEW_NAME
        The `if` statement at LINE, directly in FUNCTION's body, whose block
        always ends in `return`: move the block into a module-level function
        NEW_NAME and replace it with `return NEW_NAME(...)`.

OUTER and FUNCTION may be dotted paths through nested functions or classes
(`Relay.handle`). Both commands refuse when they cannot show the change keeps
the meaning: a captured variable assigned again later, `nonlocal`, a name not
yet bound where the partial is built, or a block that can fall through.
"""

import ast
import sys
import textwrap
from pathlib import Path
from typing import List, Set, Tuple

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def find(tree: ast.AST, dotted: str) -> ast.AST:
    """The function or class reached by following dotted names through direct children."""
    node = tree
    for name in dotted.split('.'):
        matches = [n for n in node.body if isinstance(n, (*FUNCTIONS, ast.ClassDef)) and n.name == name]
        if len(matches) != 1:
            raise SystemExit(f'{name!r} is not defined exactly once in {getattr(node, "name", "the module")}')
        node = matches[0]
    return node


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


def insert_module_function(lines: List[str], tree: ast.Module, dotted: str, block: str) -> int:
    """Insert a block just above the top-level definition that contains the dotted path. Returns lines added."""
    top = [n for n in tree.body if isinstance(n, (*FUNCTIONS, ast.ClassDef)) and n.name == dotted.split('.')[0]][0]
    first = min([top.lineno] + [d.lineno for d in top.decorator_list])
    added = block.split('\n') + ['', '']
    lines[first - 1 : first - 1] = added
    return len(added)


def ensure_import(lines: List[str], tree: ast.Module, statement: str) -> int:
    if any(line.strip() == statement for line in lines):
        return 0
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    at = imports[-1].end_lineno if imports else (tree.body[0].end_lineno if ast.get_docstring(tree) else 0)
    lines.insert(at, statement)
    return 1


def lift_closure(path: Path, outer_path: str, inner_name: str, new_name: str) -> None:
    text = path.read_text()
    lines = text.split('\n')
    tree = ast.parse(text)
    outer = find(tree, outer_path)
    inner = [n for n in outer.body if isinstance(n, FUNCTIONS) and n.name == inner_name]
    if len(inner) != 1:
        raise SystemExit(f'{inner_name} is not a function defined directly in the body of {outer_path}')
    inner = inner[0]
    if inner.decorator_list:
        raise SystemExit('decorated nested functions are not supported')
    if any(isinstance(n, (ast.Nonlocal, ast.Global)) for n in ast.walk(inner)):
        raise SystemExit(f'{inner_name} declares nonlocal or global names')
    if new_name in {n.name for n in tree.body if isinstance(n, (*FUNCTIONS, ast.ClassDef))}:
        raise SystemExit(f'{new_name} already exists at module level')
    defaults = inner.args.defaults + [d for d in inner.args.kw_defaults if d]
    in_defaults = sorted(free_names(defaults, set()) & enclosing_locals(tree, outer_path))
    if in_defaults:
        raise SystemExit(f"a default value of {inner_name} reads variables of {outer_path}: {in_defaults}")
    own = parameters(inner) | bound_in(inner)
    captured = sorted(free_names(inner.body, own) & enclosing_locals(tree, outer_path))
    if inner_name in captured:
        raise SystemExit(f'{inner_name} calls itself')
    stores = stores_with_lines(outer)
    late = sorted({name for name, line in stores if name in captured and line > inner.lineno})
    if late:
        raise SystemExit(f'captured names are assigned after the definition of {inner_name}: {late}')
    outer_bound = {name for name, _ in stores}
    from_further_out = [name for name in captured if name not in outer_bound]
    if from_further_out and '.' not in outer_path:
        raise SystemExit(f'cannot place {from_further_out}')
    if inner.args.kwarg and captured:
        raise SystemExit('the nested function takes **kwargs; captured names could collide')
    header_end = inner.body[0].lineno - 1
    indent = len(lines[inner.lineno - 1]) - len(lines[inner.lineno - 1].lstrip())
    body = textwrap.indent(textwrap.dedent('\n'.join(lines[header_end : inner.end_lineno])), '    ')
    args = ast.unparse(inner.args)
    keyword_only = ', '.join(captured)
    if not captured:
        new_args = args
    elif inner.args.kwonlyargs or inner.args.vararg:
        new_args = f'{args}, {keyword_only}'
    else:
        new_args = f'{args}, *, {keyword_only}' if args else f'*, {keyword_only}'
    returns = f' -> {ast.get_source_segment(text, inner.returns)}' if inner.returns else ''
    prefix = 'async def' if isinstance(inner, ast.AsyncFunctionDef) else 'def'
    block = f'{prefix} {new_name}({new_args}){returns}:\n{body}'
    bindings = ', '.join(f'{name}={name}' for name in captured)
    replacement = ' ' * indent + (
        f'{inner_name} = functools.partial({new_name}, {bindings})' if captured else f'{inner_name} = {new_name}'
    )
    lines[inner.lineno - 1 : inner.end_lineno] = [replacement]
    insert_module_function(lines, tree, outer_path, block)
    if captured:
        ensure_import(lines, ast.parse(text), 'import functools')
    path.write_text('\n'.join(lines))
    print(f'lifted {outer_path}.{inner_name} to {new_name}; captured {captured}')


def always_returns(statements: List[ast.stmt]) -> bool:
    """Whether control can never run off the end of the statements."""
    last = statements[-1]
    if isinstance(last, (ast.Return, ast.Raise)):
        return True
    if isinstance(last, ast.If):
        return bool(last.orelse) and always_returns(last.body) and always_returns(last.orelse)
    return False


def extract_branch(path: Path, function_path: str, line: int, new_name: str) -> None:
    text = path.read_text()
    lines = text.split('\n')
    tree = ast.parse(text)
    function = find(tree, function_path)
    statement = [n for n in function.body if isinstance(n, ast.If) and n.lineno == line]
    if len(statement) != 1:
        raise SystemExit(f'no `if` statement at line {line} directly in the body of {function_path}')
    statement = statement[0]
    block = statement.body
    if not always_returns(block):
        raise SystemExit('the block can fall through; only a block that always returns or raises can be moved')
    if any(
        isinstance(n, (ast.Nonlocal, ast.Global, ast.Yield, ast.YieldFrom, ast.Await))
        for b in block
        for n in ast.walk(b)
    ):
        raise SystemExit('the block uses nonlocal, global, yield or await')
    if new_name in {n.name for n in tree.body if isinstance(n, (*FUNCTIONS, ast.ClassDef))}:
        raise SystemExit(f'{new_name} already exists at module level')
    # An input is a name the block reads that was bound before the block began. A name bound
    # only inside the block is its own local; one bound both before and inside is passed in
    # and is then an ordinary local of the new function.
    bound_before = {name for name, at in stores_with_lines(function) if at < statement.lineno}
    outer_path = function_path.rpartition('.')[0]
    if outer_path:
        bound_before |= enclosing_locals(tree, outer_path)
    inputs = sorted(free_names(block, set()) & bound_before)
    first, last = block[0].lineno, block[-1].end_lineno
    while first > statement.lineno + 1 and lines[first - 2].strip().startswith('#'):
        first -= 1
    body = textwrap.dedent('\n'.join(lines[first - 1 : last]))
    body = textwrap.indent(body, '    ')
    new_function = f"def {new_name}(*, {', '.join(inputs)}):\n{body}" if inputs else f'def {new_name}():\n{body}'
    indent = len(lines[block[0].lineno - 1]) - len(lines[block[0].lineno - 1].lstrip())
    call = ' ' * indent + f"return {new_name}({', '.join(f'{n}={n}' for n in inputs)})"
    lines[first - 1 : last] = [call]
    insert_module_function(lines, tree, function_path, new_function)
    path.write_text('\n'.join(lines))
    print(f'moved the block at line {line} of {function_path} to {new_name}; inputs {inputs}')


def main() -> int:
    if len(sys.argv) != 6 or sys.argv[1] not in ('closure', 'branch'):
        raise SystemExit(__doc__)
    command, file_name, function_path, target, new_name = sys.argv[1:]
    before = Path(file_name).read_text()
    try:
        if command == 'closure':
            lift_closure(Path(file_name), function_path, target, new_name)
        else:
            extract_branch(Path(file_name), function_path, int(target), new_name)
        ast.parse(Path(file_name).read_text())
    except SyntaxError:
        Path(file_name).write_text(before)
        raise SystemExit('the result did not parse; the file is unchanged')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
