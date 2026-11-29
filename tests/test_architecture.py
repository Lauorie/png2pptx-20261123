"""Rules that keep the repository's structure from getting worse.

Each rule compares the code as it is with a recorded allowance. An allowance
may only shrink: when a file is split or a cycle removed, lower the number or
delete the entry in the same change. ARCHITECTURE.zh-CN.md explains the zones.
"""

import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALLOWANCES = json.loads((ROOT / 'tests/architecture_allowances.json').read_text())

# Directories whose code people change. Everything here obeys the rules below.
LIVE = (
    'full_recovery',
    'src',
    'png2pptx',
    'scripts',
    'experiment',
    'experiments',
    'chat_to_messages_adapter',
    'images_edits_adapter',
    'vendor',
)
# Directories copied from elsewhere and patched by text at prepare time; never edited in place.
FROZEN = ('backends/reference', 'third_party/arrow_geometry')
# Longest a live file may be, in lines, unless it has a recorded allowance.
FILE_LIMIT = 400
# Files the prepare step copies into a run by name; renaming one breaks every new run.
COPIED_BY_NAME = (
    'run_ppt.py',
    'scripts/ppt_worker.py',
    'scripts/lo_guard.py',
    'tests/test_full_composition.py',
    'tests/test_full_api.py',
    'tests/test_full_arrow_methods.py',
    'tests/test_full_text_occlusion.py',
    'tests/test_full_line_dedup.py',
    'tests/test_full_text_product.py',
    'tests/test_fresh_pipeline.py',
)


def tracked(*patterns: str) -> List[str]:
    """Paths git tracks under the given patterns, or skip the test outside a checkout."""
    try:
        done = subprocess.run(['git', 'ls-files', '-z', '--', *patterns], cwd=ROOT, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('not a git checkout')
    return [name for name in done.stdout.decode().split('\0') if name]


def live_python() -> List[str]:
    """Every tracked Python file a person may edit, tests excluded."""
    return [name for name in tracked('*.py') if name.split('/')[0] in LIVE or '/' not in name]


def line_count(name: str) -> int:
    return (ROOT / name).read_text(errors='replace').count('\n')


def package_imports(package: str) -> Dict[str, Set[str]]:
    """For each module directly inside a package, the sibling modules it imports."""
    folder = ROOT / package
    modules = {path.stem for path in folder.glob('*.py')}
    found: Dict[str, Set[str]] = {}
    for path in folder.glob('*.py'):
        used: Set[str] = set()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level == 1 or base == package or base.startswith(package + '.'):
                    names = [base[len(package) + 1 :] if base.startswith(package + '.') else base]
                    names += [alias.name for alias in node.names]
                    used |= {name for name in names if name in modules}
            elif isinstance(node, ast.Import):
                used |= {
                    alias.name.split('.')[1]
                    for alias in node.names
                    if alias.name.startswith(package + '.') and alias.name.split('.')[1] in modules
                }
        found[path.stem] = used - {path.stem}
    return found


def mutual_imports(package: str) -> Set[Tuple[str, str]]:
    """Pairs of modules in a package that import each other."""
    imports = package_imports(package)
    return {tuple(sorted((a, b))) for a, used in imports.items() for b in used if a in imports.get(b, ())}


def test_long_files_do_not_grow_and_no_new_file_is_long() -> None:
    allowed: Dict[str, int] = ALLOWANCES['long_files']
    grown = {name: lines for name in live_python() if (lines := line_count(name)) > allowed.get(name, FILE_LIMIT)}
    assert not grown, f'split these files or keep them under their allowance: {grown}'


def test_allowances_for_long_files_are_not_stale() -> None:
    allowed: Dict[str, int] = ALLOWANCES['long_files']
    stale = {
        name: limit for name, limit in allowed.items() if not (ROOT / name).exists() or line_count(name) <= FILE_LIMIT
    }
    assert not stale, f'these files are short enough now; delete their allowance: {stale}'


def test_full_recovery_gains_no_import_cycle() -> None:
    known = {tuple(pair) for pair in ALLOWANCES['full_recovery_mutual_imports']}
    new = mutual_imports('full_recovery') - known
    assert not new, f'these modules now import each other; move the shared part into a third module: {sorted(new)}'


def test_allowances_for_import_cycles_are_not_stale() -> None:
    known = {tuple(pair) for pair in ALLOWANCES['full_recovery_mutual_imports']}
    gone = known - mutual_imports('full_recovery')
    assert not gone, f'these modules no longer import each other; delete their allowance: {sorted(gone)}'


def test_every_full_recovery_module_says_what_it_is_for() -> None:
    silent = [
        path.name
        for path in (ROOT / 'full_recovery').glob('*.py')
        if not ast.get_docstring(ast.parse(path.read_text()))
    ]
    assert not silent, f'add a module docstring: {silent}'


def test_adapters_stand_alone() -> None:
    # They run as their own processes on another port; importing pipeline code would tie their releases together.
    others = ('full_recovery', 'shape_integration', 'png2pptx', 'run_shapes', 'run_ppt', 'experiment')
    offenders = []
    for name in tracked('chat_to_messages_adapter/*.py', 'images_edits_adapter/*.py'):
        for node in ast.walk(ast.parse((ROOT / name).read_text())):
            targets = [node.module or ''] if isinstance(node, ast.ImportFrom) and not node.level else []
            targets += [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            offenders += [(name, target) for target in targets if target.split('.')[0] in others]
    assert not offenders


def test_live_code_does_not_import_tests() -> None:
    offenders = [
        name
        for name in live_python()
        if name not in ALLOWANCES['imports_tests']
        and re.search(r'^\s*(from|import) tests\b', (ROOT / name).read_text(errors='replace'), re.M)
    ]
    assert not offenders


def test_fewer_tests_rearrange_the_import_path() -> None:
    # Two different trees are both called shape_integration; each file that edits sys.path picks one for the whole run.
    editing = [
        name
        for name in tracked('tests/*.py')
        if not name.endswith('conftest.py') and re.search(r'sys\.path(\[|\.insert|\.append)', (ROOT / name).read_text())
    ]
    assert (
        len(editing) <= ALLOWANCES['tests_editing_sys_path']
    ), 'use tests/conftest.py instead of editing sys.path in a test file'


def test_files_copied_into_runs_by_name_exist() -> None:
    missing = [name for name in COPIED_BY_NAME if not (ROOT / name).is_file()]
    assert not missing, f'full_recovery/prepare.py copies these by name: {missing}'
    prepare = (ROOT / 'full_recovery/prepare.py').read_text()
    unlisted = [name for name in COPIED_BY_NAME if Path(name).name not in prepare]
    assert not unlisted, f'no longer copied by prepare.py; remove from COPIED_BY_NAME: {unlisted}'


def test_frozen_code_is_unchanged() -> None:
    digest = hashlib.sha256()
    for name in sorted(tracked(*FROZEN)):
        path = ROOT / name
        digest.update(name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest() if path.is_file() else b'missing')
    assert (
        digest.hexdigest() == ALLOWANCES['frozen_digest']
    ), 'backends/reference or third_party/arrow_geometry changed; adapt in full_recovery and patch the run copy instead'


FUNCTION_LIMIT = 150


def functions(name: str) -> Dict[str, ast.AST]:
    """Every function of a file by dotted path, methods and nested functions included."""
    found: Dict[str, ast.AST] = {}

    def visit(node: ast.AST, path: Tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                here = (*path, child.name)
                if not isinstance(child, ast.ClassDef):
                    found['.'.join(here)] = child
                visit(child, here)
            else:
                visit(child, path)

    try:
        visit(ast.parse((ROOT / name).read_text()), ())
    except SyntaxError:
        return {}
    return found


def long_functions() -> Dict[str, int]:
    sizes = {
        f'{name}::{path}': node.end_lineno - node.lineno + 1
        for name in live_python()
        for path, node in functions(name).items()
    }
    return {key: size for key, size in sizes.items() if size > FUNCTION_LIMIT}


def has_annotations(node: ast.AST) -> bool:
    arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
    named = [a for a in arguments if a.arg not in ('self', 'cls')]
    return node.returns is not None and all(a.annotation is not None for a in named)


def unannotated_functions() -> int:
    return sum(not has_annotations(node) for name in live_python() for node in functions(name).values())


def test_long_functions_do_not_grow_and_no_new_function_is_long() -> None:
    allowed: Dict[str, int] = ALLOWANCES['long_functions']
    over = {key: size for key, size in long_functions().items() if size > allowed.get(key, FUNCTION_LIMIT)}
    assert not over, f'take these functions apart (scripts/lift.py) or keep them under their allowance: {over}'


def test_allowances_for_long_functions_are_not_stale() -> None:
    now = long_functions()
    stale = sorted(key for key in ALLOWANCES['long_functions'] if key not in now)
    assert not stale, f'no longer over {FUNCTION_LIMIT} lines; run scripts/record_allowances.py: {stale}'


def test_fewer_functions_lack_type_annotations() -> None:
    assert unannotated_functions() <= ALLOWANCES['unannotated_functions'], (
        'a function was added without full type annotations; annotate it, '
        'or run scripts/record_allowances.py after annotating others'
    )
