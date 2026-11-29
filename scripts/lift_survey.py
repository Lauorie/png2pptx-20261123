"""List the spans of a function that `lift.py span` accepts, without changing the file.

    python scripts/lift_survey.py FILE FUNCTION [--min-lines N] [--max-lines N] [--max-inputs N] [--max-outputs N]

Every run of consecutive statements directly in the body of FUNCTION is tried on a temporary copy of FILE.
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

TOOL = Path(__file__).with_name('lift.py')
Span = Tuple[int, int, int]
Found = Tuple[int, int, int, List[str], List[str]]


def candidate_spans(path: Path, function: str, least: int, most: int) -> List[Span]:
    """Every run of body statements whose size is within the limits, as (first line, last start line, size)."""
    node = find(ast.parse(path.read_text()), function)
    body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    spans = []
    for index, first in enumerate(body):
        for last in body[index:]:
            size = last.end_lineno - first.lineno + 1
            whole = first is body[0] and last is body[-1]
            if least <= size <= most and not whole:
                spans.append((first.lineno, last.lineno, size))
    return spans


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
