"""Modules that a run copies on their own must not import the rest of the project.

full_recovery/arrow_reply_repair.py and full_recovery/text_recovery_policy.py write their own source
into a run and execute it there, with nothing beside it. Splitting either into sibling modules, or
importing a project module from them, breaks that copy while every test here still passes.
"""

import ast
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
COPIED_ALONE = ("full_recovery/arrow_reply_repair.py", "full_recovery/text_recovery_policy.py")


@pytest.mark.parametrize("relative", COPIED_ALONE)
def test_a_module_copied_alone_imports_only_the_standard_library(relative: str) -> None:
    tree = ast.parse((PROJECT / relative).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{relative}:{node.lineno} imports a sibling module"
            roots = [(node.module or "").split(".")[0]]
        elif isinstance(node, ast.Import):
            roots = [alias.name.split(".")[0] for alias in node.names]
        else:
            continue
        for root in roots:
            assert root in sys.stdlib_module_names, f"{relative}:{node.lineno} imports {root}"
