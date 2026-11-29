"""scripts/annotate_observed.py writes only the annotations that observed calls settle."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

TOOL = Path(__file__).resolve().parents[1] / 'scripts/annotate_observed.py'

SOURCE = '''"""A module."""

import json


def scale(value, factor=2):
    return value * factor


def describe(row, folder, note=None):
    return json.dumps(row) + str(folder) + str(note)


def mixed(value):
    return value


def typed(value: int) -> int:
    return value
'''


def run(tmp_path: Path, observed: Dict[str, Dict], *extra: str) -> subprocess.CompletedProcess:
    (tmp_path / 'sample.py').write_text(SOURCE)
    (tmp_path / 'observed.json').write_text(json.dumps(observed))
    return subprocess.run(
        [sys.executable, str(TOOL), 'observed.json', '--write', 'sample.py', *extra],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )


def row(args: Dict[str, List[str]], returns: List[str]) -> Dict:
    return {'calls': 1, 'args': args, 'returns': returns}


def test_a_function_is_annotated_when_every_missing_piece_was_observed(tmp_path: Path) -> None:
    done = run(tmp_path, {'sample.py::scale::6': row({'value': ['int', 'float'], 'factor': ['int']}, ['float'])})
    assert done.returncode == 0, done.stderr
    text = (tmp_path / 'sample.py').read_text()
    assert 'def scale(value: float, factor: int=2) -> float:' in text.replace(' = ', '=')
    assert 'def mixed(value):' in text


def test_a_function_with_one_unsettled_parameter_is_left_exactly_as_it_was(tmp_path: Path) -> None:
    observed = {'sample.py::mixed::14': row({'value': ['str', 'List[Any]']}, ['str'])}
    done = run(tmp_path, observed)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / 'sample.py').read_text() == SOURCE


def test_none_and_a_default_of_none_make_the_type_optional_and_imports_are_added(tmp_path: Path) -> None:
    observed = {
        'sample.py::describe::10': row({'row': ['Dict[str, Any]'], 'folder': ['Path'], 'note': ['str']}, ['str']),
    }
    done = run(tmp_path, observed)
    assert done.returncode == 0, done.stderr
    text = (tmp_path / 'sample.py').read_text()
    assert 'row: Dict[str, Any], folder: Path, note: Optional[str]' in text
    assert 'from typing import Any, Dict, Optional' in text
    assert 'from pathlib import Path' in text
    compile(text, 'sample.py', 'exec')


def test_a_name_the_module_binds_to_something_else_is_not_used(tmp_path: Path) -> None:
    observed = {'sample.py::describe::12': row({'row': ['str'], 'folder': ['Path'], 'note': ['str']}, ['str'])}
    (tmp_path / 'observed.json').write_text(json.dumps(observed))
    source = SOURCE.replace('import json\n', "import json\n\nPath = 'not pathlib'\n")
    (tmp_path / 'sample.py').write_text(source)
    done = subprocess.run(
        [sys.executable, str(TOOL), 'observed.json', '--write', 'sample.py'],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert (tmp_path / 'sample.py').read_text() == source


def test_without_write_nothing_changes_and_the_count_is_reported(tmp_path: Path) -> None:
    (tmp_path / 'sample.py').write_text(SOURCE)
    (tmp_path / 'observed.json').write_text(
        json.dumps({'sample.py::scale::6': row({'value': ['int'], 'factor': ['int']}, ['int'])})
    )
    done = subprocess.run(
        [sys.executable, str(TOOL), 'observed.json', 'sample.py'], capture_output=True, text=True, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
    assert '1 function' in done.stdout
    assert (tmp_path / 'sample.py').read_text() == SOURCE


def test_the_recorder_sees_the_types_of_a_call(tmp_path: Path) -> None:
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src/thing.py').write_text('def double(value, label=None):\n    return [value, value]\n')
    (tmp_path / 'test_thing.py').write_text(
        'import sys\nsys.path.insert(0, "src")\nimport thing\n\n\ndef test_double():\n    assert thing.double(2) == [2, 2]\n'
    )
    done = subprocess.run(
        [sys.executable, '-m', 'pytest', 'test_thing.py', '-q', '-p', 'no:cacheprovider', '-p', 'observe_types'],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={'PYTHONPATH': str(TOOL.parent), 'OBSERVE_TYPES_OUT': str(tmp_path / 'seen.json'), 'PATH': '/usr/bin:/bin'},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    seen = json.loads((tmp_path / 'seen.json').read_text())
    assert seen['src/thing.py::double::1'] == {
        'calls': 1,
        'args': {'value': ['int'], 'label': ['None']},
        'returns': ['List[Any]'],
    }


ALIASED = '''"""A module."""

from PIL import Image


def shrink(picture, strict):
    return picture.size, strict


def walk(rows):
    for item in rows:
        yield item
'''


def test_two_spellings_of_one_class_and_numpy_bool_are_one_type(tmp_path: Path) -> None:
    kinds = ['Image.Image', 'other:PIL.Image.Image', 'other:PIL.PngImagePlugin.PngImageFile']
    observed = {
        'sample.py::shrink::6': row({'picture': kinds, 'strict': ['bool', 'other:numpy.bool']}, ['Tuple[Any, ...]'])
    }
    (tmp_path / 'observed.json').write_text(json.dumps(observed))
    (tmp_path / 'sample.py').write_text(ALIASED)
    done = subprocess.run(
        [sys.executable, str(TOOL), 'observed.json', '--write', 'sample.py'],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert 'def shrink(picture: Image.Image, strict: bool) -> Tuple[Any, ...]:' in (tmp_path / 'sample.py').read_text()


def test_a_generator_function_returns_an_iterator(tmp_path: Path) -> None:
    observed = {'sample.py::walk::10': row({'rows': ['List[Any]']}, ['generator'])}
    (tmp_path / 'observed.json').write_text(json.dumps(observed))
    (tmp_path / 'sample.py').write_text(ALIASED)
    done = subprocess.run(
        [sys.executable, str(TOOL), 'observed.json', '--write', 'sample.py'],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    text = (tmp_path / 'sample.py').read_text()
    assert 'def walk(rows: List[Any]) -> Iterator[Any]:' in text
    assert 'Iterator' in text.split('def shrink')[0]
