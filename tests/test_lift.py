"""scripts/lift.py moves code without changing what it computes."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / 'scripts/lift.py'

SOURCE = '''
import math


def outer(values, scale):
    offset = 10
    seen = []

    def one(value, extra=1):
        seen.append(value)
        return math.floor(value * scale) + offset + extra

    def late(value):
        return value + changed

    changed = 5
    total = sum(one(v) for v in values)
    if total > 100:
        note = 'big'
        seen.append(note)
        return total, seen
    return total + late(1), seen
'''


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)


@pytest.fixture
def module_path(tmp_path: Path) -> Path:
    path = tmp_path / 'sample.py'
    path.write_text(SOURCE)
    return path


def test_a_lifted_closure_computes_the_same_and_names_its_inputs(module_path: Path) -> None:
    expected = [load(module_path).outer(v, 2.5) for v in ([1, 2], [30, 40])]
    done = run('closure', str(module_path), 'outer', 'one', 'outer_one')
    assert done.returncode == 0, done.stderr
    lifted = load(module_path)
    assert [lifted.outer(v, 2.5) for v in ([1, 2], [30, 40])] == expected
    assert 'def outer_one(value, extra=1, *, offset, scale, seen):' in module_path.read_text()
    assert lifted.outer_one(2, offset=0, scale=1, seen=[]) == 3


def test_a_closure_whose_captured_name_is_assigned_later_is_refused(module_path: Path) -> None:
    before = module_path.read_text()
    done = run('closure', str(module_path), 'outer', 'late', 'outer_late')
    assert done.returncode != 0
    assert 'changed' in done.stderr
    assert module_path.read_text() == before


def test_a_returning_branch_becomes_a_function_with_the_same_result(module_path: Path) -> None:
    expected = [load(module_path).outer(v, 2.5) for v in ([1, 2], [30, 40])]
    line = next(i for i, text in enumerate(module_path.read_text().split('\n'), 1) if 'if total > 100' in text)
    done = run('branch', str(module_path), 'outer', str(line), 'outer_big')
    assert done.returncode == 0, done.stderr
    assert [load(module_path).outer(v, 2.5) for v in ([1, 2], [30, 40])] == expected
    assert 'return outer_big(seen=seen, total=total)' in module_path.read_text()


def test_a_branch_that_can_fall_through_is_refused(tmp_path: Path) -> None:
    path = tmp_path / 'falls.py'
    path.write_text('def f(a):\n    if a:\n        a += 1\n    a *= 2\n    return a\n')
    done = run('branch', str(path), 'f', '2', 'f_branch')
    assert done.returncode != 0
    assert 'fall through' in done.stderr


def test_a_closure_whose_default_reads_an_outer_variable_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "defaults.py"
    path.write_text("def f(a):\n    base = a + 1\n\n    def g(x, y=base):\n        return x + y\n\n    return g(1)\n")
    done = run("closure", str(path), "f", "g", "f_g")
    assert done.returncode != 0
    assert "default" in done.stderr


TAIL = '''
def f(data, keys):
    def scope():
        return len(keys)

    def clip(v):
        return max(0, v)

    d = {'n': scope()}
    if data:
        before = scope()
        keys = [k for k in keys if k]
        d['m'] = clip(before - len(keys))
        MIDDLE
    return d
'''


def tail_module(tmp_path: Path, middle: str) -> Path:
    path = tmp_path / 'tail.py'
    path.write_text(TAIL.replace('MIDDLE', middle))
    return path


def test_a_branch_followed_by_the_final_return_takes_the_return_with_it(tmp_path: Path) -> None:
    path = tail_module(tmp_path, 'd["k"] = keys')
    cases = [(1, ['a', '', 'b']), (0, ['a', ''])]
    expected = [load(path).f(*case) for case in cases]
    done = run('branch', str(path), 'f', '10', 'f_data')
    assert done.returncode == 0, done.stderr
    assert [load(path).f(*case) for case in cases] == expected
    assert 'return f_data(' in path.read_text()


def test_a_branch_that_rebinds_what_a_closure_it_calls_later_reads_is_refused(tmp_path: Path) -> None:
    path = tail_module(tmp_path, 'd["k"] = scope()')
    before = path.read_text()
    done = run('branch', str(path), 'f', '10', 'f_data')
    assert done.returncode != 0
    assert 'scope' in done.stderr and 'keys' in done.stderr
    assert path.read_text() == before


def test_a_closure_handed_to_other_code_needs_the_caller_to_vouch_for_it(tmp_path: Path) -> None:
    path = tmp_path / 'escape.py'
    path.write_text(
        'def f(data, keys, check):\n'
        '    def scope():\n        return len(keys)\n\n'
        '    d = {"n": check(scope)}\n'
        '    if data:\n        keys = []\n        d["k"] = keys\n'
        '    return d\n'
    )
    refused = run('branch', str(path), 'f', '6', 'f_data')
    assert refused.returncode != 0
    assert '--not-retained' in refused.stderr
    expected = load(path).f(1, [1, 2], lambda g: g())
    done = run('branch', str(path), 'f', '6', 'f_data', '--not-retained', 'scope')
    assert done.returncode == 0, done.stderr
    assert load(path).f(1, [1, 2], lambda g: g()) == expected


def test_a_branch_reading_what_a_closure_writes_through_nonlocal_is_refused(tmp_path: Path) -> None:
    path = tmp_path / 'counter.py'
    path.write_text(
        'def f(data):\n    count = 0\n\n'
        '    def bump():\n        nonlocal count\n        count += 1\n\n'
        '    if data:\n        bump()\n        return count\n'
        '    return -1\n'
    )
    done = run('branch', str(path), 'f', '8', 'f_data')
    assert done.returncode != 0
    assert 'nonlocal' in done.stderr


def test_a_loop_variable_reused_by_the_block_is_not_an_input(tmp_path: Path) -> None:
    path = tmp_path / 'loops.py'
    path.write_text(
        'def f(first, second):\n'
        '    total = 0\n'
        '    for item in first:\n        total += item\n'
        '    if second:\n'
        '        for item in second:\n            total += item * 2\n'
        '        with open(__file__) as handle:\n            size = len(handle.read()) > 0\n'
        '        return total, size\n'
        '    return total, None\n'
    )
    cases = [([], [1]), ([1], [2, 3]), ([4], [])]
    expected = [load(path).f(*case) for case in cases]
    done = run('branch', str(path), 'f', '5', 'f_second')
    assert done.returncode == 0, done.stderr
    assert [load(path).f(*case) for case in cases] == expected
    assert 'return f_second(second=second, total=total)' in path.read_text()


def test_an_input_that_may_not_be_bound_yet_is_refused(tmp_path: Path) -> None:
    path = tmp_path / 'maybe.py'
    path.write_text(
        'def f(a, b):\n'
        '    if a:\n        note = "a"\n'
        '    if b:\n'
        '        if a:\n            return note\n'
        '        return "b"\n'
        '    return None\n'
    )
    before = path.read_text()
    done = run('branch', str(path), 'f', '4', 'f_b')
    assert done.returncode != 0
    assert 'note' in done.stderr and 'may not be bound' in done.stderr
    assert path.read_text() == before


SPAN = '''
def f(values, flag):
    total = 0
    label = 'none'

    def describe():
        return f'{label}:{total}'

    for value in values:
        total += value
    if flag:
        label = 'flagged'
    count = len(values)
    extra = [v * 2 for v in values]
    summary = describe()
    return total, label, count, summary, len(extra)
'''


def span_module(tmp_path: Path) -> Path:
    path = tmp_path / 'span.py'
    path.write_text(SPAN)
    return path


def line_of(path: Path, start: str) -> str:
    return str(next(i for i, text in enumerate(path.read_text().split('\n'), 1) if text.strip().startswith(start)))


def test_a_span_becomes_a_function_that_returns_what_later_code_reads(tmp_path: Path) -> None:
    path = span_module(tmp_path)
    cases = [([1, 2], True), ([], False), ([5], False)]
    expected = [load(path).f(*case) for case in cases]
    done = run('span', str(path), 'f', line_of(path, 'for value'), line_of(path, 'count ='), 'f_tally')
    assert done.returncode == 0, done.stderr
    assert [load(path).f(*case) for case in cases] == expected
    text = path.read_text()
    assert 'count, label, total = f_tally(flag=flag, label=label, total=total, values=values)' in text
    assert load(path).f_tally(flag=False, label='x', total=1, values=[2]) == (1, 'x', 3)


def test_a_span_that_returns_from_the_function_is_refused(tmp_path: Path) -> None:
    path = tmp_path / 'early.py'
    path.write_text('def f(a):\n    b = a + 1\n    if b > 3:\n        return 0\n    c = b * 2\n    return c\n')
    before = path.read_text()
    done = run('span', str(path), 'f', '2', '3', 'f_part')
    assert done.returncode != 0
    assert 'the span uses return' in done.stderr
    assert path.read_text() == before


def test_a_span_must_start_and_end_on_statements_of_the_function_body(tmp_path: Path) -> None:
    path = span_module(tmp_path)
    done = run('span', str(path), 'f', line_of(path, 'total += value'), line_of(path, 'count ='), 'f_tally')
    assert done.returncode != 0
    assert 'directly in the body' in done.stderr


def test_the_name_of_an_exception_handler_is_not_an_input(tmp_path: Path) -> None:
    path = tmp_path / 'handlers.py'
    path.write_text(
        'def f(a, b):\n'
        '    notes = []\n'
        '    try:\n        notes.append(1 // a)\n    except ZeroDivisionError as exc:\n        notes.append(type(exc).__name__)\n'
        '    try:\n        notes.append(2 // b)\n    except ZeroDivisionError as exc:\n        notes.append(str(exc)[:3])\n'
        '    return notes\n'
    )
    cases = [(1, 1), (0, 1), (1, 0), (0, 0)]
    expected = [load(path).f(*case) for case in cases]
    done = run('span', str(path), 'f', '7', '7', 'f_second')
    assert done.returncode == 0, done.stderr
    assert [load(path).f(*case) for case in cases] == expected
    assert 'f_second(b=b, notes=notes)' in path.read_text()
