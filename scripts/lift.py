#!/usr/bin/env python3
"""Take a long function apart without editing a line of its body.

    python scripts/lift.py closure FILE OUTER INNER NEW_NAME
        Turn the function INNER nested in OUTER into a module-level function
        NEW_NAME. INNER may sit in a branch; in a loop only when it is called,
        never handed on, and only after its definition within the same pass. Every variable of OUTER it read implicitly becomes
        a keyword argument of the same name; OUTER binds them with
        functools.partial where the nested definition used to be.

    python scripts/lift.py branch FILE FUNCTION LINE NEW_NAME [--not-retained CLOSURE...]
        The `if` statement at LINE, directly in FUNCTION's body, whose block
        always returns, or is followed directly by the function's final
        `return`: move the block (and that return) into a module-level
        function NEW_NAME and replace it with `return NEW_NAME(...)`.
        A nested function that reads a variable the block assigns must not
        be used after the assignment. If such a function is passed to other
        code as a value, name it after --not-retained to state that nothing
        keeps it for later; the tool cannot see that.

    python scripts/lift.py span FILE FUNCTION FIRST LAST NEW_NAME [--not-retained CLOSURE...]
        The statements from the one starting at line FIRST to the one
        starting at line LAST, both in the same block of FUNCTION (its body,
        or a loop, branch, try or with inside it): move them into a
        module-level function NEW_NAME. Names they read become keyword
        arguments; names they bind that other code reads are returned.
        Refused inside a loop when they break or continue it, and inside a
        try or with when cutting them short could leave a name bound
        differently for code that runs on.

    python scripts/lift.py loop FILE FUNCTION LINE NEW_NAME [--from FIRST] [--not-retained CLOSURE...]
        The loop that starts at LINE, anywhere in FUNCTION: move its body
        into a module-level function NEW_NAME that runs one pass. A
        `continue` becomes an early return; if the body can `break`, the
        function also returns a flag and the loop breaks on it. Refused
        when the body returns from FUNCTION, or hands on a name that may
        not be bound when a pass ends early. With --from, only the rest of
        the body from the statement at line FIRST is moved, so an early
        return of FUNCTION above it can stay in the loop.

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
from lift_analysis import (
    ASSIGNED,
    FUNCTIONS,
    READ,
    bound_in,
    captures,
    closures_of,
    enclosing_locals,
    first_use,
    free_names,
    own_nodes,
    parameters,
    scope_stores,
    stores_with_lines,
)
from lift_closure_place import check_called_within_its_pass, definition_of
from lift_edit import check_closures, find, insert_module_function
from lift_loop import extract_loop
from lift_nested import Place, locate, nested_plan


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
    inner, loops = definition_of(outer, inner_name, outer_path)
    check_called_within_its_pass(outer, inner, loops)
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


def extract_branch(path: Path, function_path: str, line: int, new_name: str, not_retained: Set[str]) -> None:
    text = path.read_text()
    lines = text.split('\n')
    tree = ast.parse(text)
    function = find(tree, function_path)
    statement = [n for n in function.body if isinstance(n, ast.If) and n.lineno == line]
    if len(statement) != 1:
        raise SystemExit(f'no `if` statement at line {line} directly in the body of {function_path}')
    statement = statement[0]
    block = statement.body
    tail: List[ast.stmt] = []
    if not always_returns(block):
        rest = function.body[function.body.index(statement) + 1 :]
        if statement.orelse or len(rest) != 1 or not isinstance(rest[0], ast.Return):
            raise SystemExit(
                'the block can fall through; it can be moved only if it always returns or raises, '
                'or if the function\'s final return follows it directly'
            )
        tail = rest
    if any(
        isinstance(n, (ast.Nonlocal, ast.Global, ast.Yield, ast.YieldFrom, ast.Await))
        for b in block
        for n in ast.walk(b)
    ):
        raise SystemExit('the block uses nonlocal, global, yield or await')
    if new_name in {n.name for n in tree.body if isinstance(n, (*FUNCTIONS, ast.ClassDef))}:
        raise SystemExit(f'{new_name} already exists at module level')
    check_closures(function, block, tail, not_retained)
    # An input is a name bound before the block that some path through the block may read
    # before assigning it. A name the block always assigns first is the block's own local.
    before = function.body[: function.body.index(statement)]
    bound_before = {name for name, at in stores_with_lines(function) if at < statement.lineno}
    outer_path = function_path.rpartition('.')[0]
    outer_names = enclosing_locals(tree, outer_path) if outer_path else set()
    candidates = free_names(block + tail, set()) & (bound_before | outer_names)
    inputs = sorted(n for n in candidates if first_use(block + tail, n) == READ)
    unsure = [
        n for n in inputs if n not in parameters(function) and n not in outer_names and first_use(before, n) != ASSIGNED
    ]
    if unsure:
        raise SystemExit(f'the block reads {unsure}, which may not be bound yet on every path that reaches it')
    first, last = block[0].lineno, block[-1].end_lineno
    while first > statement.lineno + 1 and lines[first - 2].strip().startswith('#'):
        first -= 1
    body = textwrap.dedent('\n'.join(lines[first - 1 : last]))
    if tail:
        body += '\n' + textwrap.dedent('\n'.join(lines[tail[0].lineno - 1 : tail[0].end_lineno]))
    body = textwrap.indent(body, '    ')
    new_function = f"def {new_name}(*, {', '.join(inputs)}):\n{body}" if inputs else f'def {new_name}():\n{body}'
    indent = len(lines[block[0].lineno - 1]) - len(lines[block[0].lineno - 1].lstrip())
    call = ' ' * indent + f"return {new_name}({', '.join(f'{n}={n}' for n in inputs)})"
    lines[first - 1 : last] = [call]
    insert_module_function(lines, tree, function_path, new_function)
    path.write_text('\n'.join(lines))
    print(f'moved the block at line {line} of {function_path} to {new_name}; inputs {inputs}')


def extract_span(
    path: Path, function_path: str, first_line: int, last_line: int, new_name: str, not_retained: Set[str]
) -> None:
    """Move the statements from the one starting at first_line to the one starting at last_line."""
    text = path.read_text()
    lines = text.split('\n')
    tree = ast.parse(text)
    function = find(tree, function_path)
    place = locate(function.body, first_line, last_line)
    if place is None:
        raise SystemExit(
            f'lines {first_line} and {last_line} must each start a statement in the same block of {function_path}'
        )
    before, span, after = function.body[: place.begin], place.span, function.body[place.end + 1 :]
    own = own_nodes(ast.Module(body=list(span), type_ignores=[]))
    banned = (ast.Return, ast.Nonlocal, ast.Global, ast.Yield, ast.YieldFrom, ast.Await)
    if any(isinstance(n, banned) for n in own):
        raise SystemExit('the span uses return, nonlocal, global, yield or await')
    if new_name in {n.name for n in tree.body if isinstance(n, (*FUNCTIONS, ast.ClassDef))}:
        raise SystemExit(f'{new_name} already exists at module level')
    check_closures(function, span, [], not_retained)
    closures = {n: c for n, c in closures_of(function).items() if not span[0].lineno <= c.lineno <= span[-1].end_lineno}
    seen_by_closures = set().union(*(captures(name, closures) for name in closures)) if closures else set()
    outer_path = function_path.rpartition('.')[0]
    outer_names = enclosing_locals(tree, outer_path) if outer_path else set()
    if place.path:
        inputs, outputs = nested_plan(function, place, outer_names, seen_by_closures)
    else:
        inputs, outputs = top_level_plan(function, before, span, after, outer_names, seen_by_closures, first_line)
    made_here = sorted(set(outputs) & {n for n in closures_of(function) if n not in closures})
    if made_here:
        raise SystemExit(f'later code uses functions the span defines: {made_here}')
    emit_span(path, lines, tree, function_path, place, inputs, outputs, new_name, first_line)


def top_level_plan(
    function: ast.AST,
    before: List[ast.stmt],
    span: List[ast.stmt],
    after: List[ast.stmt],
    outer_names: Set[str],
    seen_by_closures: Set[str],
    first_line: int,
) -> Tuple[List[str], List[str]]:
    """The inputs and outputs of a span directly in the function body, or a refusal."""
    stores = scope_stores(span)
    # An output is a name the span binds that later code may read, directly or through a closure.
    outputs = sorted(n for n in stores if first_use(after, n) == READ or n in seen_by_closures)
    bound_before = {name for name, at in stores_with_lines(function) if at < first_line}
    candidates = (free_names(span, set()) | set(outputs)) & (bound_before | outer_names)
    # A name is an input if some path reads it before the span assigns it, or if the span
    # hands it on without always assigning it.
    inputs = sorted(
        n for n in candidates if first_use(span, n) == READ or (n in outputs and first_use(span, n) != ASSIGNED)
    )
    never_bound = sorted(n for n in outputs if n not in inputs and first_use(span, n) != ASSIGNED)
    unsure = [
        n for n in inputs if n not in parameters(function) and n not in outer_names and first_use(before, n) != ASSIGNED
    ] + never_bound
    if unsure:
        raise SystemExit(f'the span uses or hands on {unsure}, which may not be bound on every path')
    return inputs, outputs


def emit_span(
    path: Path,
    lines: List[str],
    tree: ast.Module,
    function_path: str,
    place: Place,
    inputs: List[str],
    outputs: List[str],
    new_name: str,
    first_line: int,
) -> None:
    """Write the span as a module-level function and put the call where it was."""
    first, last = place.span[0].lineno, place.span[-1].end_lineno
    indent = len(lines[first - 1]) - len(lines[first - 1].lstrip())
    while first > 1 and lines[first - 2].strip().startswith('#') and first - 1 > place.floor:
        first -= 1
    body = textwrap.indent(textwrap.dedent('\n'.join(lines[first - 1 : last])), '    ')
    if outputs:
        body += '\n    return ' + ', '.join(outputs)
    new_function = f"def {new_name}(*, {', '.join(inputs)}):\n{body}" if inputs else f'def {new_name}():\n{body}'
    call = f"{new_name}({', '.join(f'{n}={n}' for n in inputs)})"
    lines[first - 1 : last] = [' ' * indent + (f"{', '.join(outputs)} = {call}" if outputs else call)]
    insert_module_function(lines, tree, function_path, new_function)
    path.write_text('\n'.join(lines))
    print(f'moved lines {first_line}-{last} of {function_path} to {new_name}; inputs {inputs}; outputs {outputs}')


def main() -> int:
    arguments = sys.argv[1:]
    not_retained: Set[str] = set()
    if '--not-retained' in arguments:
        at = arguments.index('--not-retained')
        not_retained = set(arguments[at + 1 :])
        arguments = arguments[:at]
    start = 0
    if '--from' in arguments:
        at = arguments.index('--from')
        start = int(arguments[at + 1])
        del arguments[at : at + 2]
    if (
        not arguments
        or arguments[0] not in ('closure', 'branch', 'span', 'loop')
        or len(arguments) != (6 if arguments[0] == 'span' else 5)
    ):
        raise SystemExit(__doc__)
    command, file_name, function_path, target, *more, new_name = arguments
    before = Path(file_name).read_text()
    try:
        if command == 'closure':
            lift_closure(Path(file_name), function_path, target, new_name)
        elif command == 'loop':
            extract_loop(Path(file_name), function_path, int(target), new_name, not_retained, start)
        elif command == 'branch':
            extract_branch(Path(file_name), function_path, int(target), new_name, not_retained)
        else:
            extract_span(Path(file_name), function_path, int(target), int(more[0]), new_name, not_retained)
        ast.parse(Path(file_name).read_text())
    except SyntaxError:
        Path(file_name).write_text(before)
        raise SystemExit('the result did not parse; the file is unchanged')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
