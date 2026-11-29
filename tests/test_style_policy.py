"""The fingerprint that decides whether earlier styles may be reused covers the code that makes a style."""

from pathlib import Path

from shape_integration.styling import controller_policy
from shape_integration.styling.controller_policy import policy_files, style_policy


def test_a_module_split_off_a_fingerprinted_one_is_fingerprinted_with_it(tmp_path: Path) -> None:
    for name in ("controller.py", "controller_request.py", "model.py", "native_stroke.py", "occlusion.py"):
        (tmp_path / name).write_text("")
    for name in ("views.py", "export.py", "export_render.py", "grouping.py", "controller_notes.md"):
        (tmp_path / name).write_text("")
    assert [p.name for p in policy_files(tmp_path)] == [
        "controller.py",
        "controller_request.py",
        "export.py",
        "export_render.py",
        "model.py",
        "native_stroke.py",
        "occlusion.py",
        "views.py",
    ]


def test_the_stages_of_the_styling_run_are_in_the_fingerprint() -> None:
    policy = style_policy()
    for name in ("controller.py", "controller_request.py", "controller_review.py", "export_render.py"):
        assert name in policy, name
    assert "occlusion_paint_order.py" in policy


def test_editing_a_split_off_module_changes_the_fingerprint(tmp_path: Path, monkeypatch) -> None:
    for name in ("controller.py", "controller_request.py", "model.py", "native_stroke.py", "occlusion.py"):
        (tmp_path / name).write_text("A = 1\n")
    for name in ("views.py", "export.py"):
        (tmp_path / name).write_text("A = 1\n")
    monkeypatch.setattr(controller_policy, "__file__", str(tmp_path / "controller_policy.py"))
    before = style_policy()
    (tmp_path / "controller_request.py").write_text("A = 2\n")
    assert style_policy() != before
