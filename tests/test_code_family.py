"""A module and the modules split off it are fingerprinted as one."""

from pathlib import Path

from shape_integration.styling.code_family import family_files, family_sha


def make(folder: Path) -> None:
    for name in ("native_stroke.py", "native_stroke_profiles.py", "native.py", "stroke_fit.py"):
        (folder / name).write_text("A = 1\n")


def test_the_family_is_the_module_and_its_stem_modules(tmp_path: Path) -> None:
    make(tmp_path)
    assert [p.name for p in family_files(tmp_path, "native_stroke")] == [
        "native_stroke.py",
        "native_stroke_profiles.py",
    ]


def test_editing_any_member_changes_the_fingerprint_and_others_do_not(tmp_path: Path) -> None:
    make(tmp_path)
    before = family_sha(tmp_path, "native_stroke")
    (tmp_path / "stroke_fit.py").write_text("A = 2\n")
    assert family_sha(tmp_path, "native_stroke") == before
    (tmp_path / "native_stroke_profiles.py").write_text("A = 2\n")
    assert family_sha(tmp_path, "native_stroke") != before


def test_the_native_fitter_is_fingerprinted_with_its_family() -> None:
    import inspect

    from shape_integration.styling import native_stroke

    assert "family_sha(" in inspect.getsource(native_stroke.NativeFitter.__init__)
