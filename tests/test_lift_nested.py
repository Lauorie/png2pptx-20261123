"""scripts/lift.py span also moves statements out of a loop, a branch or a try."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any, List

TOOL = Path(__file__).resolve().parents[1] / 'scripts/lift.py'

LOOP = '''
def f(rows, limit):
    kept = []
    total = 0
    for row in rows:
        try:
            value = row * 2
            label = 'big' if value > limit else 'small'
            total += value
            if label == 'big':
                break
            kept.append((label, 10 // row))
        except ZeroDivisionError as exc:
            kept.append(type(exc).__name__)
    return kept, total
'''


def load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / 'nested.py'
    path.write_text(text)
    return path


def line_of(path: Path, start: str) -> str:
    return str(next(i for i, text in enumerate(path.read_text().split('\n'), 1) if text.strip().startswith(start)))


def results(path: Path, cases: List[tuple]) -> List[Any]:
    return [load(path).f(*case) for case in cases]


def test_statements_inside_a_loop_and_a_try_become_a_function(tmp_path: Path) -> None:
    path = write(tmp_path, LOOP)
    cases = [([1, 2, 3], 100), ([1, 0, 2], 100), ([1, 5, 2], 6), ([], 1)]
    expected = results(path, cases)
    done = run('span', str(path), 'f', line_of(path, 'value ='), line_of(path, 'total +='), 'f_measure')
    assert done.returncode == 0, done.stderr
    assert results(path, cases) == expected
    assert 'label, total = f_measure(limit=limit, row=row, total=total)' in path.read_text()


def test_a_break_that_leaves_a_loop_outside_the_span_is_refused(tmp_path: Path) -> None:
    path = write(tmp_path, LOOP)
    before = path.read_text()
    done = run('span', str(path), 'f', line_of(path, 'value ='), line_of(path, 'if label'), 'f_part')
    assert done.returncode != 0
    assert 'break or continue' in done.stderr
    assert path.read_text() == before


def test_a_name_the_handler_reads_may_not_be_bound_by_a_span_inside_the_try(tmp_path: Path) -> None:
    text = (
        'def f(a):\n'
        '    seen = None\n'
        '    try:\n'
        '        seen = a\n'
        '        ratio = 1 // a\n'
        '    except ZeroDivisionError:\n'
        '        return seen\n'
        '    return ratio\n'
    )
    path = write(tmp_path, text)
    done = run('span', str(path), 'f', '4', '5', 'f_part')
    assert done.returncode != 0
    assert 'cut short' in done.stderr
    assert path.read_text() == text


def test_a_name_first_bound_later_in_the_loop_is_not_taken_as_bound(tmp_path: Path) -> None:
    text = (
        'def f(rows):\n'
        '    out = []\n'
        '    for row in rows:\n'
        '        if row:\n'
        '            out.append(previous)\n'
        '        previous = row\n'
        '    return out\n'
    )
    path = write(tmp_path, text)
    done = run('span', str(path), 'f', '4', '4', 'f_part')
    assert done.returncode != 0
    assert 'may not be bound' in done.stderr
    assert path.read_text() == text


def test_a_value_carried_from_one_pass_to_the_next_goes_in_and_comes_back(tmp_path: Path) -> None:
    text = (
        'def f(rows):\n'
        '    best = 0\n'
        '    trail = []\n'
        '    for row in rows:\n'
        '        if row > best:\n'
        '            best = row\n'
        '        trail.append(best)\n'
        '    return trail\n'
    )
    path = write(tmp_path, text)
    cases = [([1, 3, 2, 5],), ([],), ([0, -1],)]
    expected = results(path, cases)
    done = run('span', str(path), 'f', '5', '5', 'f_best')
    assert done.returncode == 0, done.stderr
    assert results(path, cases) == expected
    assert 'best = f_best(best=best, row=row)' in path.read_text()


def test_a_branch_of_an_if_can_be_cut_too(tmp_path: Path) -> None:
    text = (
        'def f(a, flag):\n'
        '    if flag:\n'
        '        b = a + 1\n'
        '        c = b * 2\n'
        '        d = c - a\n'
        '    else:\n'
        '        d = 0\n'
        '    return d\n'
    )
    path = write(tmp_path, text)
    cases = [(1, True), (4, False)]
    expected = results(path, cases)
    done = run('span', str(path), 'f', '3', '4', 'f_part')
    assert done.returncode == 0, done.stderr
    assert results(path, cases) == expected
    assert 'c = f_part(a=a)' in path.read_text()


def test_a_scratch_name_that_other_loops_reuse_is_not_handed_back(tmp_path: Path) -> None:
    text = (
        'def f(groups):\n'
        '    out = []\n'
        '    for group in groups:\n'
        '        for item in group:\n'
        '            m = item * 2\n'
        '            out.append(m)\n'
        '        for item in group:\n'
        '            if item > 1:\n'
        '                m = item + 1\n'
        '                out.append(m)\n'
        '    return out\n'
    )
    path = write(tmp_path, text)
    cases = [([[1, 2], [3]],), ([],), ([[]],)]
    expected = results(path, cases)
    done = run('span', str(path), 'f', '7', '7', 'f_second')
    assert done.returncode == 0, done.stderr
    assert results(path, cases) == expected
    assert chr(10) + chr(32) * 8 + "f_second(group=group, out=out)" + chr(10) in path.read_text()


def test_a_name_read_on_the_next_pass_before_the_span_is_handed_back(tmp_path: Path) -> None:
    text = (
        'def f(rows):\n'
        '    last = None\n'
        '    out = []\n'
        '    for row in rows:\n'
        '        out.append(last)\n'
        '        doubled = row * 2\n'
        '        last = doubled + 1\n'
        '    return out\n'
    )
    path = write(tmp_path, text)
    cases = [([1, 2, 3],), ([],)]
    expected = results(path, cases)
    done = run('span', str(path), 'f', '6', '7', 'f_step')
    assert done.returncode == 0, done.stderr
    assert results(path, cases) == expected
    assert 'last = f_step(row=row)' in path.read_text()


def test_a_name_a_handler_of_the_enclosing_try_reads_is_handed_back(tmp_path: Path) -> None:
    text = (
        'def f(a):\n'
        '    try:\n'
        '        shown = a + 1\n'
        '        note = str(shown)\n'
        '        ratio = 1 // a\n'
        '    except ZeroDivisionError:\n'
        '        return note\n'
        '    return ratio\n'
    )
    path = write(tmp_path, text)
    cases = [(1,), (0,)]
    expected = results(path, cases)
    done = run('span', str(path), 'f', '3', '4', 'f_note')
    assert done.returncode == 0, done.stderr
    assert results(path, cases) == expected
    assert 'note = f_note(a=a)' in path.read_text()
