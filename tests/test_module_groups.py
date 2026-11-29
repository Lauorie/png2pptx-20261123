"""Every module of full_recovery belongs to exactly one group of the table in ARCHITECTURE.zh-CN.md.

The package is flat: a module's name is what tells a reader, and an agent choosing where to put new
code, which part of the system it belongs to. The table in section 4 of the architecture document is
the list of groups. This test reads that table, so the document cannot drift from the code.
"""

import fnmatch
import re
from pathlib import Path
from typing import Dict, List

PROJECT = Path(__file__).resolve().parents[1]


def group_patterns() -> Dict[str, str]:
    """Name pattern -> the group (its description) that the table assigns it to."""
    text = (PROJECT / "ARCHITECTURE.zh-CN.md").read_text()
    table = text[text.index("| 前缀 | 职责 | 入口模块 |") : text.index("**依赖方向**")]
    patterns: Dict[str, str] = {}
    for row in table.split("\n")[2:]:
        cells = row.split("|")
        if len(cells) < 3:
            continue
        for pattern in re.findall(r"`([^`]+)`", cells[1]):
            assert pattern not in patterns, f"{pattern} is listed twice in the table"
            patterns[pattern] = cells[2].strip()
    return patterns


def groups_of(module: str, patterns: Dict[str, str]) -> List[str]:
    """The groups a module name falls in; a pattern that names it exactly beats the wildcards."""
    if module in patterns:
        return [patterns[module]]
    return sorted({group for pattern, group in patterns.items() if fnmatch.fnmatchcase(module, pattern)})


def test_the_table_has_groups() -> None:
    assert len(set(group_patterns().values())) >= 8


def test_every_module_belongs_to_exactly_one_group() -> None:
    patterns = group_patterns()
    modules = sorted(p.stem for p in (PROJECT / "full_recovery").glob("*.py") if p.stem != "__init__")
    homeless = [m for m in modules if not groups_of(m, patterns)]
    torn = {m: groups_of(m, patterns) for m in modules if len(groups_of(m, patterns)) > 1}
    assert not homeless, (
        f"{homeless} match no row of the table in ARCHITECTURE.zh-CN.md section 4: "
        "rename the module to take a group's prefix, or add its name to the row it belongs to"
    )
    assert not torn, f"these modules match more than one group: {torn}"


def test_every_pattern_of_the_table_still_matches_a_module() -> None:
    patterns = group_patterns()
    modules = [p.stem for p in (PROJECT / "full_recovery").glob("*.py")]
    stale = [pattern for pattern in patterns if not any(fnmatch.fnmatchcase(m, pattern) for m in modules)]
    assert not stale, f"the table lists patterns that match no module any more: {stale}"
