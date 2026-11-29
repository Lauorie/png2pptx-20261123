"""Record the types project functions are called with and return while pytest runs.

    PYTHONPATH=scripts OBSERVE_TYPES_OUT=/tmp/observed.json python -m pytest tests -p observe_types

Needs Python 3.12 (sys.monitoring). Nothing in the project is changed; one JSON file is written, keyed by
`path::function::first line`, for scripts/annotate_observed.py to read. Only code under AREAS is recorded, and
at most CAP calls of each function, so a run costs little more than the tests themselves.
"""

import atexit
import json
import os
import pathlib
import sys
import types
from typing import Any, Dict, Optional

ROOT = os.getcwd() + os.sep
AREAS = ('src' + os.sep, 'full_recovery' + os.sep, 'png2pptx' + os.sep, 'scripts' + os.sep, 'run_shapes', 'experiment')
CAP = 300
TOOL = 4
SEEN: Dict[str, Dict[str, Any]] = {}


def describe(value: Any) -> str:
    """The annotation a value stands for, one level deep; `other:<class>` when there is no plain one."""
    if value is None:
        return 'None'
    kind = type(value)
    if kind in (bool, int, float, str, bytes):
        return kind.__name__
    if isinstance(value, pathlib.PurePath):
        return 'Path'
    if kind is dict:
        keys = list(value)[:20]
        if not keys:
            return 'Dict'
        return 'Dict[str, Any]' if all(type(key) is str for key in keys) else 'Dict[Any, Any]'
    plain = {list: 'List[Any]', tuple: 'Tuple[Any, ...]', set: 'Set[Any]', frozenset: 'Set[Any]'}
    if kind in plain:
        return plain[kind]
    if kind.__module__ == 'numpy' and kind.__name__ == 'ndarray':
        return 'np.ndarray'
    if any(base.__module__ == 'PIL.Image' and base.__name__ == 'Image' for base in kind.__mro__):
        return 'Image.Image'
    if kind.__module__ == 'concurrent.futures.thread' and kind.__name__ == 'ThreadPoolExecutor':
        return 'ThreadPoolExecutor'
    if kind in (types.FunctionType, types.MethodType, types.BuiltinFunctionType) or kind.__name__ == 'partial':
        return 'Callable[..., Any]'
    return f'other:{kind.__module__}.{kind.__qualname__}'


def wanted(code: types.CodeType) -> bool:
    """Whether a code object is a named function of the project."""
    name = code.co_filename
    return name.startswith(ROOT) and name[len(ROOT) :].startswith(AREAS) and not code.co_name.startswith('<')


def entry(code: types.CodeType) -> Dict[str, Any]:
    """The record of one function."""
    key = f'{code.co_filename[len(ROOT):]}::{code.co_name}::{code.co_firstlineno}'
    return SEEN.setdefault(key, {'calls': 0, 'args': {}, 'returns': []})


def on_start(code: types.CodeType, offset: int) -> Optional[object]:
    """Record the type of each argument of a call."""
    if not wanted(code):
        return sys.monitoring.DISABLE
    row = entry(code)
    row['calls'] += 1
    if row['calls'] > CAP:
        return sys.monitoring.DISABLE
    frame = sys._getframe(1)
    for name in code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]:
        if name in frame.f_locals:
            kinds = row['args'].setdefault(name, [])
            kind = describe(frame.f_locals[name])
            if kind not in kinds:
                kinds.append(kind)
    return None


def on_return(code: types.CodeType, offset: int, value: Any) -> Optional[object]:
    """Record the type a call returns; a generator function is recorded as such."""
    if not wanted(code):
        return sys.monitoring.DISABLE
    row = entry(code)
    if len(row['returns']) > 8:
        return sys.monitoring.DISABLE
    kind = 'generator' if code.co_flags & 0x20 else describe(value)
    if kind not in row['returns']:
        row['returns'].append(kind)
    return None


def write() -> None:
    """Save what was seen."""
    with open(os.environ.get('OBSERVE_TYPES_OUT', 'observed_types.json'), 'w') as handle:
        json.dump(SEEN, handle)


sys.monitoring.use_tool_id(TOOL, 'observe_types')
sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_START, on_start)
sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_RETURN, on_return)
sys.monitoring.set_events(TOOL, sys.monitoring.events.PY_START | sys.monitoring.events.PY_RETURN)
atexit.register(write)
