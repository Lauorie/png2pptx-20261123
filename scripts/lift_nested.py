"""Where a span of statements sits inside a function, and what moving it out of a loop, branch or try needs."""

import ast
from dataclasses import dataclass
from typing import Iterator, List, Optional, Set, Tuple

from lift_analysis import (
    ASSIGNED,
    FUNCTIONS,
    READ,
    UNTOUCHED,
    first_use,
    free_names,
    own_nodes,
    parameters,
    scope_stores,
)
from lift_analysis import stores_with_lines

LOOPS = (ast.For, ast.AsyncFor, ast.While)
SIMPLE_BINDINGS = (ast.Assign, ast.AugAssign, ast.AnnAssign)


@dataclass(frozen=True)
class Step:
    """One statement around the span: the block of it that holds the span, and what ran before it."""

    statement: ast.stmt
    owner: ast.AST
    block: List[ast.stmt]
    preceding: List[ast.stmt]
    following: List[ast.stmt]


@dataclass(frozen=True)
class Place:
    """A run of statements in one block, and the statements around that block, outermost first."""

    block: List[ast.stmt]
    begin: int
    end: int
    path: Tuple[Step, ...]

    @property
    def span(self) -> List[ast.stmt]:
        return self.block[self.begin : self.end + 1]

    @property
    def floor(self) -> int:
        """The last line before the span that belongs to other code."""
        if self.begin:
            return self.block[self.begin - 1].end_lineno
        return self.path[-1].owner.lineno if self.path else 0


def blocks_of(statement: ast.stmt) -> Iterator[Tuple[ast.AST, List[ast.stmt]]]:
    """The statement blocks directly inside a compound statement, each with the node that heads it."""
    for field in ('body', 'orelse', 'finalbody'):
        block = getattr(statement, field, None)
        if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
            yield statement, block
    for handler in getattr(statement, 'handlers', ()):
        yield handler, handler.body
    for case in getattr(statement, 'cases', ()):
        yield statement, case.body


def locate(block: List[ast.stmt], first_line: int, last_line: int, path: Tuple[Step, ...] = ()) -> Optional[Place]:
    """Find the block in which both lines start a statement, searching inward from the given block."""
    starts = [s.lineno for s in block]
    if first_line in starts and last_line in starts and first_line <= last_line:
        return Place(block, starts.index(first_line), starts.index(last_line), path)
    for index, statement in enumerate(block):
        if (
            isinstance(statement, (*FUNCTIONS, ast.ClassDef))
            or not statement.lineno <= first_line <= statement.end_lineno
        ):
            continue
        for owner, inner in blocks_of(statement):
            found = locate(
                inner, first_line, last_line, (*path, Step(statement, owner, inner, block[:index], block[index + 1 :]))
            )
            if found:
                return found
    return None


def leaves_outer_loop(nodes: List[ast.AST], inside_loop: bool = False) -> bool:
    """Whether a break or continue among the nodes belongs to a loop that is not among them."""
    for node in nodes:
        if isinstance(node, (ast.Break, ast.Continue)) and not inside_loop:
            return True
        if isinstance(node, (*FUNCTIONS, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, LOOPS):
            if leaves_outer_loop(node.body, True) or leaves_outer_loop(node.orelse, inside_loop):
                return True
            continue
        if leaves_outer_loop(list(ast.iter_child_nodes(node)), inside_loop):
            return True
    return False


def bound_on_the_way(path: Tuple[Step, ...]) -> Set[str]:
    """Names the statements around the span bind before their block starts: loop targets, `with ... as`, `except ... as`."""
    names: Set[str] = set()
    for step in path:
        statement = step.statement
        targets: List[ast.AST] = []
        if isinstance(statement, (ast.For, ast.AsyncFor)) and step.block is statement.body:
            targets.append(statement.target)
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            targets.extend(item.optional_vars for item in statement.items if item.optional_vars is not None)
        for target in targets:
            names |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
        if isinstance(step.owner, ast.ExceptHandler) and step.owner.name:
            names.add(step.owner.name)
    return names


def settled_by_last_statement(span: List[ast.stmt], name: str) -> bool:
    """Whether the span binds the name only as the final act of its last statement, so nothing can fail after."""
    last = span[-1]
    if name in scope_stores(span[:-1]) or not isinstance(last, SIMPLE_BINDINGS):
        return False
    targets = last.targets if isinstance(last, ast.Assign) else [last.target]
    plain = (ast.Name, ast.Tuple, ast.List, ast.Starred)
    return all(isinstance(n, (*plain, ast.expr_context)) for target in targets for n in ast.walk(target))


def check_cut_short(function: ast.AST, place: Place, outputs: List[str], seen_by_closures: Set[str]) -> None:
    """Inside a try or with, a span that fails half way must not leave a name differently bound for code that runs on."""
    guards = [s for s in place.path if isinstance(s.statement, (ast.Try, ast.With, ast.AsyncWith))]
    if not guards:
        return
    region = guards[-1].block
    low, high = region[0].lineno, region[-1].end_lineno
    loads = [n for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]
    exposed = []
    for name in outputs:
        if settled_by_last_statement(place.span, name):
            continue
        contained = all(low <= n.lineno <= high for n in loads if n.id == name)
        if name in seen_by_closures or not contained or first_use(region, name) != ASSIGNED:
            exposed.append(name)
    if exposed:
        raise SystemExit(
            f'the span sits in a try or with and binds {exposed}; if it is cut short, code that runs on could see them'
        )


def read_later(place: Place, name: str) -> bool:
    """Whether code that can run after the span may read the name before assigning it again."""
    state = first_use(place.block[place.end + 1 :], name)
    for step in reversed(place.path):
        if state != UNTOUCHED:
            break
        statement = step.statement
        maybe: List[List[ast.stmt]] = []
        if isinstance(statement, LOOPS):
            maybe.append([statement])
        if isinstance(statement, ast.Try):
            blocks = [statement.body, statement.orelse, statement.finalbody, *(h.body for h in statement.handlers)]
            maybe.extend(b for b in blocks if b is not step.block)
        if any(first_use(block, name) == READ for block in maybe):
            return True
        state = first_use(step.following, name)
    return state == READ


def nested_plan(
    function: ast.AST, place: Place, outer_names: Set[str], seen_by_closures: Set[str], own_loop: bool = False
) -> Tuple[List[str], List[str]]:
    """The inputs and outputs of a span that is not directly in the function body, or a refusal.

    Later code is what can run once the span is done: the rest of its block, a loop around it coming
    round again, the other blocks of a try around it, and what follows each statement around it.
    """
    span = place.span
    first, last = span[0].lineno, span[-1].end_lineno
    if not own_loop and leaves_outer_loop(list(span)):
        raise SystemExit('the span has a break or continue for a loop outside it')
    stores = scope_stores(span)
    outputs = sorted(n for n in stores if n in seen_by_closures or read_later(place, n))
    on_the_way = bound_on_the_way(place.path)
    given = parameters(function) | outer_names | on_the_way
    elsewhere = {name for name, at in stores_with_lines(function) if not first <= at <= last}
    candidates = (free_names(span, set()) | set(outputs)) & (elsewhere | given)
    inputs = sorted(
        n for n in candidates if first_use(span, n) == READ or (n in outputs and first_use(span, n) != ASSIGNED)
    )
    before = [s for step in place.path for s in step.preceding] + place.block[: place.begin]
    never_bound = sorted(n for n in outputs if n not in inputs and first_use(span, n) != ASSIGNED)
    unsure = [n for n in inputs if n not in given and first_use(before, n) != ASSIGNED] + never_bound
    if unsure:
        raise SystemExit(f'the span uses or hands on {unsure}, which may not be bound on every path')
    deleted = {
        t.id for n in own_nodes(function) if isinstance(n, ast.Delete) for t in n.targets if isinstance(t, ast.Name)
    }
    if deleted & (set(inputs) | set(outputs)):
        raise SystemExit(f'the function deletes {sorted(deleted & (set(inputs) | set(outputs)))}')
    check_cut_short(function, place, outputs, seen_by_closures)
    return inputs, outputs
