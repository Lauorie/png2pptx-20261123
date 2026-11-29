"""Tests of code that runs inside the text branch.

The text branch imports the frozen text backend's `shape_integration`, which is
a different tree from `src/shape_integration` under the same name. One process
can hold only one of them, so these tests live apart from `tests/` and
`scripts/check_suite.sh` runs them in a process of their own.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / 'backends/reference/shape_text_glm_geometry_20261019'

sys.path[:0] = [str(BACKEND / 'src'), str(BACKEND / 'vendor'), str(BACKEND), str(ROOT)]


def _shared():
    """tests/conftest.py, loaded by path because this file has the same module name."""
    spec = importlib.util.spec_from_file_location('png2pptx_tests_conftest', ROOT / 'tests/conftest.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_configure(config) -> None:
    _shared().pytest_configure(config)
