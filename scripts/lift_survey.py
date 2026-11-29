"""List the spans of a function that `lift.py span` accepts, without changing the file.

    python scripts/lift_survey.py FILE FUNCTION [--min-lines N] [--max-lines N] [--max-inputs N] [--max-outputs N]

Every run of consecutive statements in the body of FUNCTION, and in each block nested in it, is tried on a temporary copy of FILE.
Each accepted span is printed as `FIRST-LAST  SIZE lines  inputs [...]  outputs [...]`, largest first, where
FIRST and LAST are the line numbers to hand to `lift.py span FILE FUNCTION FIRST LAST NEW_NAME`.
Defaults: 40 to 150 lines, at most 10 inputs and 3 outputs. A span with many inputs makes a helper that is
shorter but no easier to read; prefer a smaller span with a narrow interface.
"""

import argparse
import ast
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

from lift_edit import find
from lift_nested import blocks_of

TOOL = Path(__file__).with_name('lift.py')
Span = Tuple[int, int, int]
Found = Tuple[int, int, int, List[str], List[str]]


def runs_of(block: List[ast.stmt], least: int, most: int, whole_allowed: bool) -> List[Span]:
    """Every run of consecutive statements of one block whose size is within the limits."""
    spans = []
    for index, first in enumerate(block):
        for last in block[index:]:
            size = last.end_lineno - first.lineno + 1
            whole = first is block[0] and last is block[-1]
            if least <= size <= most and (whole_allowed or not whole):
                spans.append((first.lineno, last.lineno, size))
    return spans


def candidate_spans(path: Path, function: str, least: int, most: int) -> List[Span]:
    """Runs of statements in the body and in every block nested in it, as (first line, last start line, size)."""
    node = find(ast.parse(path.read_text()), function)
    body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    spans = runs_of(body, least, most, whole_allowed=False)
    pending = list(body)
    while pending:
        statement = pending.pop()
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for _, block in blocks_of(statement):
            spans.extend(runs_of(block, least, most, whole_allowed=True))
            pending.extend(block)
    return sorted(set(spans))


def attempt(path: Path, function: str, span: Span) -> Optional[Found]:
    """Try one span on a copy of the file; return what it reads and hands on, or None when it is refused."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / path.name
        shutil.copy(path, copy)
        command = [sys.executable, str(TOOL), 'span', str(copy), function, str(span[0]), str(span[1]), 'survey_probe_']
        done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        return None
    match = re.search(r'inputs (\[.*?\])(?:; outputs (\[.*?\]))?', done.stdout)
    inputs = ast.literal_eval(match.group(1)) if match else []
    outputs = ast.literal_eval(match.group(2)) if match and match.group(2) else []
    return (*span, inputs, outputs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('file', type=Path)
    parser.add_argument('function')
    parser.add_argument('--min-lines', type=int, default=40)
    parser.add_argument('--max-lines', type=int, default=150)
    parser.add_argument('--max-inputs', type=int, default=10)
    parser.add_argument('--max-outputs', type=int, default=3)
    args = parser.parse_args()
    spans = candidate_spans(args.file, args.function, args.min_lines, args.max_lines)
    with ThreadPoolExecutor(max_workers=8) as pool:
        tried = list(pool.map(lambda span: attempt(args.file, args.function, span), spans))
    found = [f for f in tried if f and len(f[3]) <= args.max_inputs and len(f[4]) <= args.max_outputs]
    for first, last, size, inputs, outputs in sorted(found, key=lambda f: (-f[2], f[0])):
        print(f'{first}-{last}  {size} lines  inputs {inputs}' + (f'  outputs {outputs}' if outputs else ''))
    print(f'{len(found)} of {len(spans)} spans accepted within the limits')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
