"""A module and the modules split off it (`stem_*.py`), fingerprinted as one.

Caches and reuse records are keyed by the text of the code that produced them. When a module is
split, the key has to follow the code into the new files, or an edit there leaves stale results
looking current.
"""

import hashlib
from pathlib import Path
from typing import List


def family_files(folder: Path, stem: str) -> List[Path]:
    """`stem.py` and every `stem_*.py` in a folder, sorted by name."""
    return sorted({folder / f'{stem}.py', *folder.glob(f'{stem}_*.py')})


def family_sha(folder: Path, stem: str) -> str:
    """One SHA-256 over the names and contents of a module's family."""
    digest = hashlib.sha256()
    for path in family_files(folder, stem):
        digest.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()
