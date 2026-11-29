"""scripts/lift_survey.py lists the spans of a function that lift.py span accepts, without changing the file."""

import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / 'scripts/lift_survey.py'

SOURCE = '''
def report(rows, limit):
    kept = []
    for row in rows:
        if row > limit:
            kept.append(row)
    total = sum(kept)
    mean = total / max(len(kept), 1)
    spread = max(kept, default=0) - min(kept, default=0)
    lines = []
    lines.append(f'kept {len(kept)}')
    lines.append(f'mean {mean}')
    lines.append(f'spread {spread}')
    return lines
'''


def survey(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    path = tmp_path / 'sample.py'
    path.write_text(SOURCE)
    return subprocess.run(
        [sys.executable, str(TOOL), str(path), 'report', '--min-lines', '3', *extra], capture_output=True, text=True
    )


def test_accepted_spans_are_listed_with_their_inputs_and_outputs(tmp_path: Path) -> None:
    done = survey(tmp_path)
    assert done.returncode == 0, done.stderr
    # The list and the loop that fills it: reads rows and limit, hands on kept.
    assert "3-4  4 lines  inputs ['limit', 'rows']  outputs ['kept']" in done.stdout


def test_the_file_is_not_changed(tmp_path: Path) -> None:
    done = survey(tmp_path)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / 'sample.py').read_text() == SOURCE


def test_limits_on_inputs_and_outputs_filter_the_list(tmp_path: Path) -> None:
    done = survey(tmp_path, '--max-outputs', '0')
    assert done.returncode == 0, done.stderr
    assert "outputs ['kept']" not in done.stdout


def test_a_function_that_does_not_exist_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / 'sample.py'
    path.write_text(SOURCE)
    done = subprocess.run([sys.executable, str(TOOL), str(path), 'missing'], capture_output=True, text=True)
    assert done.returncode != 0


WRAPPED = '''
def guarded(rows, limit, log):
    try:
        kept = []
        for row in rows:
            if row > limit:
                kept.append(row)
        total = sum(kept)
        log.append(total)
    except ValueError:
        log.append('failed')
    return log
'''


def test_spans_inside_a_compound_statement_are_listed_too(tmp_path: Path) -> None:
    path = tmp_path / 'wrapped.py'
    path.write_text(WRAPPED)
    done = subprocess.run(
        [sys.executable, str(TOOL), str(path), 'guarded', '--min-lines', '3'], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    # The list and the loop that fills it sit inside the try block.
    assert "4-5  4 lines  inputs ['limit', 'rows']  outputs ['kept']" in done.stdout
    assert path.read_text() == WRAPPED
