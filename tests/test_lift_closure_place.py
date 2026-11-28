"""lift.py closure also takes a function defined inside a loop or a branch, when early binding cannot differ."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOL = Path(__file__).resolve().parents[1] / 'scripts/lift.py'

IN_A_LOOP = '''
def outer(rows, scale):
    total = []
    for row in rows:
        base = row * scale

        def shifted(step):
            return base + step + row

        total.append(shifted(1) + shifted(2))
    return total
'''


def load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lift(tmp_path: Path, source: str, inner: str = 'shifted') -> tuple:
    path = tmp_path / 'sample.py'
    path.write_text(source)
    done = subprocess.run(
        [sys.executable, str(TOOL), 'closure', str(path), 'outer', inner, 'outer_' + inner],
        capture_output=True,
        text=True,
    )
    return path, done


def test_a_closure_defined_and_called_within_one_pass_of_a_loop_is_lifted(tmp_path: Path) -> None:
    path = tmp_path / 'before.py'
    path.write_text(IN_A_LOOP)
    expected = load(path).outer([1, 2, 3], 10)
    path, done = lift(tmp_path, IN_A_LOOP)
    assert done.returncode == 0, done.stderr
    assert load(path).outer([1, 2, 3], 10) == expected
    assert 'def outer_shifted(step, *, base, row):' in path.read_text()
    assert '        shifted = functools.partial(outer_shifted, base=base, row=row)' in path.read_text()


def test_a_closure_kept_beyond_its_pass_is_refused(tmp_path: Path) -> None:
    # Called after the loop, each kept closure reads the last row; a partial would freeze its own row.
    source = IN_A_LOOP.replace('total.append(shifted(1) + shifted(2))', 'total.append(shifted)').replace(
        'return total', 'return [f(1) for f in total]'
    )
    path, done = lift(tmp_path, source)
    assert done.returncode != 0
    assert 'handed on' in done.stderr
    assert path.read_text() == source


def test_a_closure_called_before_its_definition_in_a_later_pass_is_refused(tmp_path: Path) -> None:
    source = '''
def outer(rows):
    out = []
    for index, row in enumerate(rows):
        if index:
            out.append(shifted(0))

        def shifted(step):
            return row + step
    return out
'''
    path, done = lift(tmp_path, source)
    assert done.returncode != 0
    assert 'outside the pass' in done.stderr
    assert path.read_text() == source


def test_a_closure_called_after_its_loop_is_refused(tmp_path: Path) -> None:
    source = IN_A_LOOP.replace('return total', 'return total + [shifted(0)]')
    path, done = lift(tmp_path, source)
    assert done.returncode != 0
    assert 'outside the pass' in done.stderr


def test_a_closure_read_by_another_function_is_refused(tmp_path: Path) -> None:
    source = IN_A_LOOP.replace('total.append(shifted(1) + shifted(2))', 'total.append(lambda: shifted(1))')
    path, done = lift(tmp_path, source)
    assert done.returncode != 0
    assert 'another function' in done.stderr


def test_a_closure_defined_in_a_branch_outside_any_loop_is_lifted(tmp_path: Path) -> None:
    source = '''
def outer(value, wide):
    if wide:
        factor = 3

        def shifted(step):
            return value * factor + step

        return shifted(1)
    return value
'''
    path = tmp_path / 'before.py'
    path.write_text(source)
    expected = [load(path).outer(2, wide) for wide in (True, False)]
    path, done = lift(tmp_path, source)
    assert done.returncode == 0, done.stderr
    assert [load(path).outer(2, wide) for wide in (True, False)] == expected


def test_two_definitions_of_one_name_are_refused(tmp_path: Path) -> None:
    source = '''
def outer(value, wide):
    if wide:
        def shifted(step):
            return value + step
    else:
        def shifted(step):
            return value - step
    return shifted(1)
'''
    path, done = lift(tmp_path, source)
    assert done.returncode != 0
    assert 'exactly once' in done.stderr
