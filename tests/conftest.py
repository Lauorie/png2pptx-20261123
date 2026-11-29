"""Environment every test needs, set once instead of in each test file."""

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The import tree for everything under tests/: the live shape_integration, its vendored
# prompt contract, and the repository root. A test that needs the text backend's tree
# belongs in tests_text_backend/ instead.
IMPORT_PATH = (ROOT / 'src', ROOT / 'vendor', ROOT)
if __name__ == 'conftest':
    sys.path[:0] = [str(folder) for folder in IMPORT_PATH if str(folder) not in sys.path]


def _renderer() -> str:
    """The real LibreOffice binary, bypassing the slot guard a run installs on this machine."""
    bundled = ROOT / '.runtime/arrow_renderer/soffice'
    if bundled.is_file():
        return str(bundled)
    return shutil.which('soffice') or shutil.which('libreoffice') or ''


def pytest_configure(config) -> None:
    # A run replaces /usr/bin/libreoffice with scripts/lo_guard.py, which refuses to
    # start without these two variables. Tests render too, outside any run.
    if 'PPT_RENDER_LOCK_DIR' not in os.environ:
        os.environ['PPT_RENDER_LOCK_DIR'] = tempfile.mkdtemp(prefix='png2pptx-test-render-locks-')
    if 'PPT_LIBREOFFICE_RAW' not in os.environ and _renderer():
        os.environ['PPT_LIBREOFFICE_RAW'] = _renderer()
