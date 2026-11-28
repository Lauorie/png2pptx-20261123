"""The shape entry script travels with the modules split off it."""

from pathlib import Path

from full_recovery.shape_entry import shape_entry_files


def test_the_entry_script_and_its_split_off_modules_are_named(tmp_path: Path) -> None:
    for name in ("run_shapes.py", "run_shapes_case.py", "run_styling.py", "run.py", "run_shapes_notes.txt"):
        (tmp_path / name).write_text("")
    assert [p.name for p in shape_entry_files(tmp_path)] == ["run_shapes.py", "run_shapes_case.py"]


def test_the_project_itself_has_its_entry_script() -> None:
    project = Path(__file__).resolve().parents[1]
    assert "run_shapes.py" in [p.name for p in shape_entry_files(project)]
