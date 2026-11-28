"""scripts/move_definitions.py moves top-level definitions and leaves both modules working."""

import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / 'scripts/move_definitions.py'


def call(package: Path, expression: str) -> str:
    code = f'import {package.name}.a as a, {package.name}.b as b; print({expression})'
    done = subprocess.run([sys.executable, '-c', code], cwd=package.parent, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def make_package(tmp_path: Path, source: str) -> Path:
    package = tmp_path / 'sample_package'
    package.mkdir()
    (package / '__init__.py').write_text('')
    (package / 'base.py').write_text('def helper():\n    return 7\n')
    (package / 'a.py').write_text(source)
    return package


def test_moved_code_keeps_the_names_a_star_import_gave_it(tmp_path: Path) -> None:
    package = make_package(
        tmp_path, 'from .base import *\n\n\ndef f():\n    return helper() + 1\n\n\ndef g():\n    return f() * 2\n'
    )
    done = subprocess.run(
        [sys.executable, str(TOOL), str(package), 'a', 'b', 'Moved.', 'f'], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert call(package, '(b.f(), a.f(), a.g())') == '(8, 8, 16)'


def test_a_definition_that_needs_one_left_behind_is_refused(tmp_path: Path) -> None:
    package = make_package(tmp_path, 'def f():\n    return 1\n\n\ndef g():\n    return f() * 2\n')
    before = (package / 'a.py').read_text()
    done = subprocess.run(
        [sys.executable, str(TOOL), str(package), 'a', 'b', 'Moved.', 'g'], capture_output=True, text=True
    )
    assert done.returncode != 0
    assert 'f' in done.stderr
    assert (package / 'a.py').read_text() == before and not (package / 'b.py').exists()
