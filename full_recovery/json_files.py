"""Read, write and fingerprint the small files a run is made of.

These three helpers used to live in `prepare`, so every module that needed
them imported the whole preparation step, and the preparation step imported
those modules back. They have no dependencies of their own.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Union

PathLike = Union[str, Path]


def read(path: PathLike) -> Any:
    """Return the JSON document stored at a path."""
    return json.loads(Path(path).read_text())


def sha(path: PathLike) -> str:
    """Return the SHA-256 of a file's bytes, as lowercase hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path: PathLike, data: Any) -> None:
    """Write a value as indented JSON, creating the parent directories.

    The write is not atomic. Use `atomic_json.save` for a file another process
    may read while it is being written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
