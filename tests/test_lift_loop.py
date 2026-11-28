"""scripts/lift.py loop turns the body of a loop into a function that reports how the pass ended."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any, List

TOOL = Path(__file__).resolve().parents[1] / 'scripts/lift.py'


def load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / 'loops.py'
    path.write_text(text)
    return path


def results(path: Path, cases: List[tuple]) -> List[Any]:
    return [load(path).f(*case) for case in cases]


PAIRS = (
    'def f(rows, limit):\n'
    '    pairs = []\n'
    '    skipped = 0\n'
    '    for i, a in enumerate(rows):\n'
    '        for b in rows[i + 1 :]:\n'
    '            if a == b:\n'
    '                skipped += 1\n'
    '                continue\n'
    '            gap = abs(a - b)\n'
    '            if gap > limit:\n'
    '                continue\n'
    '            pairs.append((a, b, gap))\n'
    '    return pairs, skipped\n'
)


def test_a_body_that_continues_becomes_a_function_that_returns_early(tmp_path: Path) -> None:
    path = write(tmp_path, PAIRS)
    cases = [([1, 2, 2, 9], 3), ([], 1), ([5, 5], 0)]
    expected = results(path, cases)
    done = run('loop', str(path), 'f', '5', 'f_pair')
    assert done.returncode == 0, done.stderr
    assert results(path, cases) == expected
    text = path.read_text()
    assert '            skipped = f_pair(a=a, b=b, limit=limit, pairs=pairs, skipped=skipped)\n' in text
    assert 'continue' not in text


def test_a_body_that_breaks_reports_it_and_the_loop_breaks(tmp_path: Path) -> None:
    text = (
        'def f(rows, limit):\n'
        '    total = 0\n'
        '    for row in rows:\n'
        '        if row < 0:\n'
        '            continue\n'
        '        total += row\n'
        '        if total > limit:\n'
        '            break\n'
        '    else:\n'
        '        total = -total\n'
        '    return total\n'
    )
    path = write(tmp_path, text)
    cases = [([1, -1, 2, 50, 3], 10), ([1, 2], 10), ([], 1)]
    expected = results(path, cases)
    done = run('loop', str(path), 'f', '3', 'f_add')
    assert done.returncode == 0, done.stderr
    assert results(path, cases) == expected
    after = path.read_text()
    assert 'leave, total = f_add(limit=limit, row=row, total=total)' in after and 'if leave:' in after


def test_a_name_first_bound_in_the_body_and_read_after_the_loop_is_refused_when_a_pass_can_end_early(
    tmp_path: Path,
) -> None:
    text = (
        'def f(rows):\n'
        '    for row in rows:\n'
        '        if not row:\n'
        '            continue\n'
        '        last = row\n'
        '    return last\n'
    )
    path = write(tmp_path, text)
    done = run('loop', str(path), 'f', '2', 'f_step')
    assert done.returncode != 0
    assert 'may not be bound' in done.stderr
    assert path.read_text() == text


def test_a_body_that_returns_from_the_function_is_refused(tmp_path: Path) -> None:
    text = 'def f(rows):\n    for row in rows:\n        if row:\n            return row\n    return None\n'
    path = write(tmp_path, text)
    done = run('loop', str(path), 'f', '2', 'f_step')
    assert done.returncode != 0
    assert 'return' in done.stderr
    assert path.read_text() == text


def test_the_rest_of_a_pass_can_be_moved_leaving_an_early_return_of_the_function_in_the_loop(tmp_path: Path) -> None:
    text = (
        'def f(rows, dry):\n'
        '    seen = []\n'
        '    for row in rows:\n'
        '        if dry:\n'
        '            return None\n'
        '        if row < 0:\n'
        '            continue\n'
        '        seen.append(row)\n'
        '        if row > 9:\n'
        '            break\n'
        '    return seen\n'
    )
    path = write(tmp_path, text)
    cases = [([1, -2, 3, 10, 4], False), ([1], True), ([], False)]
    expected = results(path, cases)
    done = run('loop', str(path), 'f', '3', 'f_rest', '--from', '6')
    assert done.returncode == 0, done.stderr
    assert results(path, cases) == expected
    after = path.read_text()
    assert 'leave = f_rest(row=row, seen=seen)' in after and '            return None\n' in after
