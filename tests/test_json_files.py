"""The three file helpers every stage shares."""

import hashlib
import json
from pathlib import Path

from full_recovery import json_files, prepare


def test_save_then_read_returns_the_value_and_creates_parents(tmp_path: Path) -> None:
    target = tmp_path / 'a/b/value.json'
    json_files.save(target, {'名字': [1, 2.5, None]})
    assert json_files.read(target) == {'名字': [1, 2.5, None]}
    assert target.read_text().endswith('\n')
    assert '名字' in target.read_text()  # written as text, not as \u escapes


def test_sha_is_the_sha256_of_the_bytes(tmp_path: Path) -> None:
    target = tmp_path / 'blob'
    target.write_bytes(b'abc')
    assert json_files.sha(target) == hashlib.sha256(b'abc').hexdigest()


def test_prepare_still_offers_the_same_helpers() -> None:
    # Older modules and run copies import them from prepare.
    assert prepare.read is json_files.read
    assert prepare.save is json_files.save
    assert prepare.sha is json_files.sha


def test_saved_text_is_plain_indented_json(tmp_path: Path) -> None:
    target = tmp_path / 'value.json'
    json_files.save(target, {'b': 1, 'a': [1]})
    assert target.read_text() == json.dumps({'b': 1, 'a': [1]}, ensure_ascii=False, indent=2) + '\n'
