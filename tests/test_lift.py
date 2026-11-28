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
    path.write_text('def f(a):\n    if a:\n        a += 1\n    return a\n')
    done = run('branch', str(path), 'f', '2', 'f_branch')
    assert done.returncode != 0
    assert 'fall through' in done.stderr


def test_a_closure_whose_default_reads_an_outer_variable_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "defaults.py"
    path.write_text("def f(a):\n    base = a + 1\n\n    def g(x, y=base):\n        return x + y\n\n    return g(1)\n")
    done = run("closure", str(path), "f", "g", "f_g")
    assert done.returncode != 0
    assert "default" in done.stderr
