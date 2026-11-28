"""Turn the body of a loop into a function: `continue` becomes an early return, `break` a returned flag."""

import ast
import re
import textwrap
from pathlib import Path
from typing import List, Set, Tuple

from lift_analysis import ASSIGNED, FUNCTIONS, bound_in, captures, closures_of, enclosing_locals, first_use
from lift_analysis import own_nodes, parameters
from lift_edit import check_closures, find, insert_module_function
from lift_nested import LOOPS, bound_on_the_way, locate, nested_plan

FLAG = 'leave'


def own_exits(nodes: List[ast.AST]) -> List[ast.stmt]:
    """The break and continue statements among the nodes that end a pass of the loop whose body they are."""
    found: List[ast.stmt] = []
    for node in nodes:
        if isinstance(node, (ast.Break, ast.Continue)):
            found.append(node)
        elif not isinstance(node, (*FUNCTIONS, ast.Lambda, ast.ClassDef, *LOOPS)):
            found.extend(own_exits(list(ast.iter_child_nodes(node))))
        elif isinstance(node, LOOPS):
            found.extend(own_exits(node.orelse))
    return found


def plan_loop(
    function: ast.AST, loop: ast.stmt, body: List[ast.stmt], outer_names: Set[str], seen_by_closures: Set[str]
) -> Tuple[List[str], List[str], List[ast.stmt]]:
    """Inputs, outputs and early exits of a loop body, or a refusal."""
    place = locate(function.body, body[0].lineno, body[-1].lineno)
    if place is None or not place.path or place.path[-1].statement is not loop or place.span != body:
        raise SystemExit('the loop body could not be located')
    banned = (ast.Return, ast.Nonlocal, ast.Global, ast.Yield, ast.YieldFrom, ast.Await)
    if any(isinstance(n, banned) for n in own_nodes(ast.Module(body=list(body), type_ignores=[]))):
        raise SystemExit('the loop body uses return, nonlocal, global, yield or await')
    inputs, outputs = nested_plan(function, place, outer_names, seen_by_closures, own_loop=True)
    exits = own_exits(list(body))
    if exits:
        # A pass that ends early hands back every output, so each must already be bound when the pass starts.
        before = [s for step in place.path for s in step.preceding]
        given = parameters(function) | outer_names | bound_on_the_way(place.path)
        late = [n for n in outputs if n not in inputs and n not in given and first_use(before, n) != ASSIGNED]
        if late:
            raise SystemExit(f'the loop body hands on {late}, which may not be bound when a pass ends early')
        inputs = sorted(set(inputs) | set(outputs))
    return inputs, outputs, exits


def extract_loop(
    path: Path, function_path: str, line: int, new_name: str, not_retained: Set[str], start: int = 0
) -> None:
    """Move the body of the loop that starts at the line, or the rest of it from the statement at `start`."""
    text = path.read_text()
    lines = text.split('\n')
    tree = ast.parse(text)
    function = find(tree, function_path)
    loops = [n for n in own_nodes(function) if isinstance(n, LOOPS) and n.lineno == line]
    if not loops:
        raise SystemExit(f'no loop of {function_path} starts at line {line}')
    loop = loops[0]
    starts = [s.lineno for s in loop.body]
    if start and start not in starts:
        raise SystemExit(f'line {start} does not start a statement of the loop body')
    body = loop.body[starts.index(start) :] if start else loop.body
    if new_name in {n.name for n in tree.body if isinstance(n, (*FUNCTIONS, ast.ClassDef))}:
        raise SystemExit(f'{new_name} already exists at module level')
    check_closures(function, body, [], not_retained)
    first, last = body[0].lineno, body[-1].end_lineno
    closures = {n: c for n, c in closures_of(function).items() if not first <= c.lineno <= last}
    seen_by_closures = set().union(*(captures(name, closures) for name in closures)) if closures else set()
    if set(closures_of(function)) - set(closures):
        raise SystemExit('the loop body defines functions')
    outer_path = function_path.rpartition('.')[0]
    outer_names = enclosing_locals(tree, outer_path) if outer_path else set()
    inputs, outputs, exits = plan_loop(function, loop, body, outer_names, seen_by_closures)
    breaks = any(isinstance(e, ast.Break) for e in exits)
    if breaks and FLAG in bound_in(function):
        raise SystemExit(f'the function already uses the name {FLAG}')
    handed = ', '.join(outputs)

    def ending(leaving: bool) -> str:
        parts = ([str(leaving)] if breaks else []) + ([handed] if outputs else [])
        return ('return ' + ', '.join(parts)).rstrip()

    for node in exits:
        old = lines[node.lineno - 1]
        if not re.fullmatch(r'\s*(continue|break)\s*(#.*)?', old):
            raise SystemExit(f'line {node.lineno} does more than break or continue')
        lines[node.lineno - 1] = old[: len(old) - len(old.lstrip())] + ending(isinstance(node, ast.Break))
    floor = loop.body[loop.body.index(body[0]) - 1].end_lineno if body[0] is not loop.body[0] else loop.lineno
    while first > floor + 1 and lines[first - 2].strip().startswith('#'):
        first -= 1
    indent = len(lines[body[0].lineno - 1]) - len(lines[body[0].lineno - 1].lstrip())
    moved = textwrap.indent(textwrap.dedent('\n'.join(lines[first - 1 : last])), '    ')
    if breaks or outputs:
        moved += '\n    ' + ending(False)
    header = f"def {new_name}(*, {', '.join(inputs)}):" if inputs else f'def {new_name}():'
    call = f"{new_name}({', '.join(f'{n}={n}' for n in inputs)})"
    targets = ([FLAG] if breaks else []) + outputs
    replacement = [' ' * indent + (f"{', '.join(targets)} = {call}" if targets else call)]
    if breaks:
        replacement += [' ' * indent + f'if {FLAG}:', ' ' * (indent + 4) + 'break']
    lines[first - 1 : last] = replacement
    insert_module_function(lines, tree, function_path, header + '\n' + moved)
    path.write_text('\n'.join(lines))
    print(
        f'moved the body of the loop at line {line} of {function_path} to {new_name}; inputs {inputs}; outputs {outputs}'
    )
