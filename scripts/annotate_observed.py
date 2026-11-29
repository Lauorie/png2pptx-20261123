"""Annotate functions with the types observed while the tests ran (see scripts/observe_types.py).

    python scripts/annotate_observed.py OBSERVED.json [--write] [FILE...]

A function is touched only when every annotation it lacks is settled by what was observed: one type, None
plus one type, or int and float. Otherwise it is left exactly as it was. Without FILE the live Python files
git tracks are used; without --write nothing is changed and the count is printed.

The annotations are lower bounds: what the tests passed, which may be narrower than what a function accepts.
Run scripts/normalize.py afterwards; signatures are written on one line.
"""

import ast
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

AREAS = ('src/', 'full_recovery/', 'png2pptx/', 'scripts/', 'run_shapes', 'experiment/')
TYPING = ('Any', 'Dict', 'List', 'Tuple', 'Set', 'Optional', 'Callable', 'Sequence', 'Union', 'Iterator')
NUMBER = {
    'int': 'int',
    'float': 'float',
    'other:numpy.float64': 'float',
    'other:numpy.float32': 'float',
    'other:numpy.int64': 'int',
}
PLAIN = ('str', 'bool', 'bytes', 'Path', 'Dict[Any, Any]', 'List[Any]', 'Tuple[Any, ...]', 'Set[Any]')
PLAIN += ('np.ndarray', 'Callable[..., Any]', 'Image.Image', 'ThreadPoolExecutor')
# A name used in an annotation must mean this in the module, or be free for the import to be added.
ORIGIN = {'Path': ('pathlib', 'Path'), 'np': ('numpy', None), 'Image': ('PIL', 'Image')}
ORIGIN['ThreadPoolExecutor'] = ('concurrent.futures', 'ThreadPoolExecutor')
MUST_EXIST = ('np', 'Image', 'ThreadPoolExecutor')
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
Edit = Tuple[int, int, str]


# Other spellings of one class: the per-process recorder names classes in full, and a PNG is an image.
SAME = {
    'other:PIL.Image.Image': 'Image.Image',
    'other:PIL.PngImagePlugin.PngImageFile': 'Image.Image',
    'other:PIL.JpegImagePlugin.JpegImageFile': 'Image.Image',
    'other:concurrent.futures.thread.ThreadPoolExecutor': 'ThreadPoolExecutor',
    'other:numpy.bool': 'bool',
    'other:numpy.bool_': 'bool',
}


def settle(kinds: List[str], optional: bool = False) -> Optional[str]:
    """The one annotation a set of observed kinds stands for, or None when they do not agree."""
    seen = {SAME.get(kind, kind) for kind in kinds}
    if seen == {'generator'}:
        return 'Iterator[Any]'
    if 'None' in seen:
        optional = True
        seen.discard('None')
    if not seen or 'generator' in seen:
        return None
    if seen <= set(NUMBER):
        base = 'int' if {NUMBER[kind] for kind in seen} == {'int'} else 'float'
    elif seen <= {'Dict[str, Any]', 'Dict'} and 'Dict[str, Any]' in seen:
        base = 'Dict[str, Any]'
    elif seen == {'str', 'Path'}:
        base = 'Union[str, Path]'
    elif seen == {'List[Any]', 'Tuple[Any, ...]'}:
        base = 'Sequence[Any]'
    elif len(seen) == 1 and next(iter(seen)) in PLAIN:
        base = next(iter(seen))
    else:
        return None
    return f'Optional[{base}]' if optional else base


def header_end(lines: List[str], function: ast.AST) -> Optional[int]:
    """Index of the line that ends the `def` header."""
    for last in range(function.lineno - 1, function.body[0].lineno - 1):
        try:
            ast.parse(textwrap.dedent('\n'.join(lines[function.lineno - 1 : last + 1])) + '\n    pass')
        except SyntaxError:
            continue
        return last
    return None


def bound_names(tree: ast.Module) -> Dict[str, Tuple[Optional[str], Optional[str]]]:
    """What each top-level name of a module is bound to: (module, name) for imports, ('local', None) otherwise."""
    bound: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            bound.update({alias.asname or alias.name: (node.module, alias.name) for alias in node.names})
        elif isinstance(node, ast.Import):
            bound.update({alias.asname or alias.name.split('.')[0]: (alias.name, None) for alias in node.names})
        elif isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            bound[node.name] = ('local', None)
        elif isinstance(node, ast.Assign):
            bound.update({target.id: ('local', None) for target in node.targets if isinstance(target, ast.Name)})
    return bound


def names_in(annotations: List[str]) -> Set[str]:
    """The identifiers a list of annotations uses."""
    text = ' '.join(annotations)
    for mark in '[],.':
        text = text.replace(mark, ' ')
    return set(text.split())


def usable(names: Set[str], bound: Dict[str, Tuple[Optional[str], Optional[str]]]) -> bool:
    """Whether every name can be used in this module without changing what an existing name means."""
    for name in names:
        expected = ORIGIN.get(name, ('typing', name) if name in TYPING else None)
        if expected is None:
            continue
        if name in bound and bound[name] != expected:
            return False
        if name not in bound and name in MUST_EXIST:
            return False
    return True


def planned_header(
    lines: List[str], function: ast.AST, row: Dict[str, Any], bound: Dict
) -> Optional[Tuple[Edit, Set[str]]]:
    """The new header of a function and the names it needs, or None when something is not settled."""
    arguments = function.args
    named = [a for a in arguments.posonlyargs + arguments.args + arguments.kwonlyargs if a.arg not in ('self', 'cls')]
    missing = [a for a in named if a.annotation is None]
    starred = [a for a in (arguments.vararg, arguments.kwarg) if a is not None and a.annotation is None]
    if starred or (not missing and function.returns is not None) or function.body[0].lineno == function.lineno:
        return None
    positional = arguments.posonlyargs + arguments.args
    defaults = dict(zip([a.arg for a in positional[len(positional) - len(arguments.defaults) :]], arguments.defaults))
    defaults.update({a.arg: d for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults) if d is not None})
    chosen = {}
    for argument in missing:
        default = defaults.get(argument.arg)
        none_default = isinstance(default, ast.Constant) and default.value is None
        chosen[argument.arg] = settle(row['args'].get(argument.arg, []), none_default)
    returns = ast.unparse(function.returns) if function.returns is not None else None
    if returns is None:
        kinds = set(row['returns'])
        returns = 'None' if kinds == {'None'} or function.name == '__init__' else settle(sorted(kinds))
    end = header_end(lines, function)
    if end is None or returns is None or not all(chosen.values()):
        return None
    if '#' in '\n'.join(lines[function.lineno - 1 : end + 1]):
        return None
    names = names_in([*chosen.values(), returns if function.returns is None else ''])
    if not usable(names, bound):
        return None
    for argument in missing:
        argument.annotation = ast.Name(chosen[argument.arg])
    first = lines[function.lineno - 1]
    indent = first[: len(first) - len(first.lstrip())]
    prefix = 'async def' if isinstance(function, ast.AsyncFunctionDef) else 'def'
    header = f'{indent}{prefix} {function.name}({ast.unparse(arguments)}) -> {returns}:'
    return (function.lineno - 1, end, header), names


def add_imports(lines: List[str], tree: ast.Module, needed: Set[str], bound: Dict, first_edit: int) -> None:
    """Add the typing and pathlib imports the new annotations need, in place."""
    typing_names = sorted(name for name in needed if name in TYPING and name not in bound)
    extra = []
    single = [
        n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == 'typing' and n.lineno == n.end_lineno
    ]
    if typing_names and single and single[0].lineno <= first_edit and all(not a.asname for a in single[0].names):
        have = sorted({alias.name for alias in single[0].names} | set(typing_names))
        lines[single[0].lineno - 1] = 'from typing import ' + ', '.join(have)
    elif typing_names:
        extra.append('from typing import ' + ', '.join(typing_names))
    if 'Path' in needed and 'Path' not in bound:
        extra.append('from pathlib import Path')
    if not extra:
        return
    at = 0
    for index, node in enumerate(tree.body):
        docstring = index == 0 and isinstance(node, ast.Expr) and isinstance(getattr(node, 'value', None), ast.Constant)
        if docstring or (isinstance(node, ast.ImportFrom) and node.module == '__future__'):
            at = node.end_lineno
        else:
            break
    lines[at:at] = ([''] if at else []) + extra


def annotate_file(name: str, observed: Dict[str, Any], write: bool) -> Tuple[int, int]:
    """Annotate one file; return how many functions were settled and how many observed ones were not."""
    path = Path(name)
    text = path.read_text()
    lines = text.split('\n')
    tree = ast.parse(text)
    bound = bound_names(tree)
    edits: List[Edit] = []
    needed: Set[str] = set()
    unsettled = 0
    for function in [node for node in ast.walk(tree) if isinstance(node, FUNCTIONS)]:
        first = min([function.lineno] + [d.lineno for d in function.decorator_list])
        row = observed.get(f'{name}::{function.name}::{first}')
        complete = function.returns is not None and all(
            a.annotation is not None
            for a in function.args.posonlyargs + function.args.args + function.args.kwonlyargs
            if a.arg not in ('self', 'cls')
        )
        if row is None or complete:
            continue
        plan = planned_header(lines, function, row, bound)
        if plan is None:
            unsettled += 1
            continue
        edits.append(plan[0])
        needed |= plan[1]
    if edits and write:
        for start, end, header in sorted(edits, reverse=True):
            lines[start : end + 1] = [header]
        add_imports(lines, tree, needed, bound, min(edit[0] for edit in edits))
        new = '\n'.join(lines)
        ast.parse(new)
        path.write_text(new)
    return len(edits), unsettled


def main() -> int:
    arguments = [a for a in sys.argv[1:] if a != '--write']
    if not arguments:
        print(__doc__)
        return 2
    observed = json.loads(Path(arguments[0]).read_text())
    files = arguments[1:]
    if not files:
        tracked = subprocess.run(['git', 'ls-files', '*.py'], capture_output=True, text=True, check=True).stdout.split()
        files = [name for name in tracked if name.startswith(AREAS)]
    write = '--write' in sys.argv
    done = left = 0
    for name in files:
        settled, unsettled = annotate_file(name, observed, write)
        done += settled
        left += unsettled
    verb = 'annotated' if write else 'can be annotated'
    print(f'{done} function{"" if done == 1 else "s"} {verb}; {left} observed but not settled')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
