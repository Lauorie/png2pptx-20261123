#!/usr/bin/env python3
"""Reformat Python files and prove the change is layout only.

Every file is formatted with ruff and then compared with its original by
syntax tree. A file whose tree would change is left untouched and reported, so
running this can never alter what the code does.

    tools-venv/bin/python scripts/normalize.py full_recovery/compose.py [...]
    tools-venv/bin/python scripts/normalize.py --check full_recovery   # report only
    python scripts/normalize.py --same-as REVISION                     # prove a past reformat changed layout only
"""

import argparse
import ast
import inspect
import logging
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]


def tree(text: str) -> str:
    """The syntax tree of a source text, without positions.

    Docstrings are compared after the indentation clean-up Python itself
    applies when showing them, because the formatter re-indents them.
    """
    parsed = ast.parse(text)
    for node in ast.walk(parsed):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        first = node.body[0] if node.body else None
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            first.value.value = inspect.cleandoc(first.value.value)
    return ast.dump(parsed, include_attributes=False)


def python_files(targets: Iterable[Path]) -> List[Path]:
    """The Python files named by the targets, directories expanded."""
    found: List[Path] = []
    for target in targets:
        found += sorted(target.rglob('*.py')) if target.is_dir() else [target]
    return found


def formatted(path: Path, ruff: str) -> str:
    """The file's text as ruff would lay it out, read from standard output."""
    done = subprocess.run(
        [ruff, 'format', '--config', str(ROOT / 'pyproject.toml'), '--stdin-filename', str(path), '-'],
        input=path.read_text(),
        capture_output=True,
        text=True,
    )
    if done.returncode:
        raise ValueError(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else 'ruff failed')
    return done.stdout


def same_as(revision: str) -> int:
    """Compare every Python file changed since a revision with its old version by syntax tree.

    Returns:
        The number of files whose tree differs, was added or was removed.
    """
    names = subprocess.run(
        ['git', 'diff', '--name-only', revision, '--', '*.py'], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    different = 0
    for name in names:
        old = subprocess.run(['git', 'show', f'{revision}:{name}'], cwd=ROOT, capture_output=True, text=True)
        path = ROOT / name
        if old.returncode or not path.is_file():
            different += 1
            logger.error('ADDED OR REMOVED %s', name)
        elif tree(old.stdout) != tree(path.read_text()):
            different += 1
            logger.error('DIFFERENT %s', name)
    logger.info('%d Python file(s) changed since %s, %d with a different syntax tree', len(names), revision, different)
    return different


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('targets', nargs='*', type=Path)
    parser.add_argument(
        '--same-as', metavar='REVISION', help='compare the working tree with a revision and write nothing'
    )
    parser.add_argument('--check', action='store_true', help='report what would change and write nothing')
    parser.add_argument('--ruff', default=str(Path(sys.executable).with_name('ruff')))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if args.same_as:
        return 1 if same_as(args.same_as) else 0
    changed = refused = 0
    for path in python_files(args.targets):
        before = path.read_text()
        try:
            after = formatted(path, args.ruff)
        except ValueError as error:
            refused += 1
            logger.error('REFUSED %s: %s', path, error)
            continue
        if after == before:
            continue
        if tree(after) != tree(before):
            refused += 1
            logger.error('REFUSED %s: formatting would change the syntax tree', path)
            continue
        changed += 1
        if not args.check:
            path.write_text(after)
        logger.info('%s %s', 'would reformat' if args.check else 'reformatted', path)
    logger.info('%d file(s) %s, %d refused', changed, 'would change' if args.check else 'changed', refused)
    return 1 if refused else 0


if __name__ == '__main__':
    raise SystemExit(main())
