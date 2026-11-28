"""Where the shape branch lives, and how it reads, writes and fingerprints files."""

from typing import Any, Dict

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def save(path: Path, value: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()
