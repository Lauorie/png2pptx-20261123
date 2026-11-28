#!/usr/bin/env python3
"""Write tests/architecture_allowances.json from the repository as it is now.

Run it after paying structural debt down (a file split, a cycle removed, a long
function taken apart) so that the allowance shrinks with it. `git add` new
files first: the rules look at tracked files only. Never run it to make room
for new debt; `tests/test_architecture.py` exists to stop that.
"""

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'tests/architecture_allowances.json'


def load_rules() -> Any:
    """tests/test_architecture.py as a module; it reads the allowance file while loading."""
    spec = importlib.util.spec_from_file_location('architecture_rules', ROOT / 'tests/test_architecture.py')
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    return rules


def measure(rules: Any) -> Dict[str, Any]:
    digest = hashlib.sha256()
    for name in sorted(rules.tracked(*rules.FROZEN)):
        path = ROOT / name
        digest.update(name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest() if path.is_file() else b'missing')
    live = rules.live_python()
    imports_tests = re.compile(r'^\s*(from|import) tests\b', re.M)
    edits_path = re.compile(r'sys\.path(\[|\.insert|\.append)')
    test_files = [n for n in rules.tracked('tests/*.py') if not n.endswith('conftest.py')]
    return {
        'long_files': {n: rules.line_count(n) for n in sorted(live) if rules.line_count(n) > rules.FILE_LIMIT},
        'long_functions': dict(sorted(rules.long_functions().items())),
        'unannotated_functions': rules.unannotated_functions(),
        'full_recovery_mutual_imports': sorted(list(pair) for pair in rules.mutual_imports('full_recovery')),
        'imports_tests': sorted(n for n in live if imports_tests.search((ROOT / n).read_text(errors='replace'))),
        'tests_editing_sys_path': len([n for n in test_files if edits_path.search((ROOT / n).read_text())]),
        'frozen_digest': digest.hexdigest(),
    }


def main() -> int:
    value = measure(load_rules())
    TARGET.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    summary = {key: len(item) if isinstance(item, (dict, list)) else item for key, item in value.items()}
    sys.stdout.write(json.dumps(summary) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
