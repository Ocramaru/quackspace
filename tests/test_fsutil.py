"""Unwritable generated artifacts are skipped, recorded and reported."""

from __future__ import annotations

from pathlib import Path

from quack import fsutil
from quack.cli import main
from quack.scaffold import scaffold_root


def _readonly(path: Path, monkeypatch) -> None:
    real = Path.write_text

    def write_text(self, *args, **kwargs):
        if self == path:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)


def test_write_generated_records_a_skip(tmp_path, monkeypatch):
    target = tmp_path / "out.md"
    fsutil.drain_skipped()
    _readonly(target, monkeypatch)

    assert fsutil.write_generated(target, "x") is False
    skipped = fsutil.drain_skipped()

    assert [p for p, _ in skipped] == [target]
    assert fsutil.drain_skipped() == []


def test_write_generated_if_changed_skips_identical_text(tmp_path):
    target = tmp_path / "out.md"
    assert fsutil.write_generated(target, "x", if_changed=True) is True
    assert fsutil.write_generated(target, "x", if_changed=True) is False
    assert fsutil.drain_skipped() == []


def test_reindex_summarizes_and_verbose_lists_skipped_paths(tmp_path, monkeypatch, capsys):
    root = scaffold_root(str(tmp_path / "space"))
    notes = root / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("# A\n")
    blocked = notes / ".index.yaml"
    _readonly(blocked, monkeypatch)

    assert main(["reindex", "--root", str(root)]) == 0
    quiet = capsys.readouterr().out
    assert "skipped 1 unwritable path(s)" in quiet
    assert str(blocked) not in quiet

    (notes / "b.md").write_text("# B\n")
    assert main(["reindex", "--verbose", "--root", str(root)]) == 0
    loud = capsys.readouterr().out
    assert f"{blocked} (Permission denied)" in loud
