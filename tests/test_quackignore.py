"""Tests for IgnoreRuleset — gitignore-style .quackignore semantics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from quack import core, index_store
from quack.core import IgnoreRuleset, load_ignores, walk
from quack.indexer import reindex
from quack.scaffold import ROOT_QUACKIGNORE, scaffold_root
from quack.search import search, search_folders
from quack.sync import pending_work


def ruleset(*lines: str) -> IgnoreRuleset:
    return IgnoreRuleset.build(set(), list(lines))


# ── plain name patterns ────────────────────────────────────────────────────────

def test_plain_name_matches_basename_anywhere():
    rs = ruleset("dist")
    assert rs.is_ignored("dist", "dist")
    assert rs.is_ignored("dist", "src/dist")
    assert not rs.is_ignored("dist2", "src/dist2")


def test_glob_matches_basename_anywhere():
    rs = ruleset("*.lock")
    assert rs.is_ignored("yarn.lock", "yarn.lock")
    assert rs.is_ignored("Cargo.lock", "vendor/Cargo.lock")
    assert not rs.is_ignored("lockfile", "lockfile")


# ── root-anchored patterns (/pattern) ─────────────────────────────────────────

def test_anchored_matches_only_at_root():
    rs = ruleset("/dist")
    assert rs.is_ignored("dist", "dist")
    assert not rs.is_ignored("dist", "src/dist")


def test_anchored_glob():
    rs = ruleset("/build*")
    assert rs.is_ignored("build", "build")
    assert rs.is_ignored("build-output", "build-output")
    assert not rs.is_ignored("build", "src/build")


# ── path patterns (contain /) ─────────────────────────────────────────────────

def test_path_pattern_matches_full_rel():
    rs = ruleset("vendor/generated")
    assert rs.is_ignored("generated", "vendor/generated")
    assert not rs.is_ignored("generated", "src/generated")
    assert not rs.is_ignored("generated", "generated")


def test_path_glob():
    rs = ruleset("docs/*/auto")
    assert rs.is_ignored("auto", "docs/api/auto")
    assert rs.is_ignored("auto", "docs/cli/auto")
    assert not rs.is_ignored("auto", "docs/auto")


# ── negation / exceptions (!pattern) ──────────────────────────────────────────

def test_negation_re_includes_after_wildcard():
    rs = ruleset("*.log", "!important.log")
    assert rs.is_ignored("debug.log", "debug.log")
    assert not rs.is_ignored("important.log", "important.log")


def test_negation_re_includes_specific_path():
    rs = ruleset("build", "!build/keep-me")
    assert rs.is_ignored("build", "build")
    # A file inside build/ that matches the negation should not be ignored
    assert not rs.is_ignored("keep-me", "build/keep-me")


def test_negation_order_matters_last_wins():
    # ignore, un-ignore, re-ignore — last rule (ignore) wins
    rs = ruleset("*.tmp", "!scratch.tmp", "*.tmp")
    assert rs.is_ignored("scratch.tmp", "scratch.tmp")


def test_negation_un_ignore_then_stays():
    rs = ruleset("dist", "!dist")
    assert not rs.is_ignored("dist", "dist")


# ── comments and blank lines ───────────────────────────────────────────────────

def test_comments_and_blanks_ignored():
    rs = ruleset("# this is a comment", "", "  # indented", "dist")
    assert rs.is_ignored("dist", "dist")
    assert not rs.is_ignored("comment", "comment")


# ── trailing slash stripped ────────────────────────────────────────────────────

def test_trailing_slash_stripped():
    rs = ruleset("build/")
    assert rs.is_ignored("build", "build")


# ── builtins cannot be negated ────────────────────────────────────────────────

def test_builtins_override_negation():
    rs = IgnoreRuleset.build({"node_modules"}, ["!node_modules"])
    # builtins check happens before user rules; negation cannot override
    assert rs.is_ignored("node_modules", "node_modules")


# ── load_ignores integration ──────────────────────────────────────────────────

def test_load_ignores_returns_ruleset(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    (root / ".gitignore").write_text("git-output\n")
    (root / ".quackignore").write_text("dist\n!dist/keep\n/output\n")
    rs = load_ignores(root)
    assert isinstance(rs, IgnoreRuleset)
    assert rs.is_ignored("git-output", "git-output")
    assert rs.is_ignored("dist", "dist")
    assert not rs.is_ignored("keep", "dist/keep")
    assert rs.is_ignored("output", "output")
    assert not rs.is_ignored("output", "src/output")


@pytest.mark.parametrize("name", [
    ".venv", "venv", "node_modules", ".runs", "dist", "build",
    "__pycache__", ".pytest_cache",
])
def test_common_generated_directory_is_ignored_by_default(tmp_path, name):
    generated = tmp_path / name
    generated.mkdir()
    (generated / "artifact.txt").write_text("generated")
    (tmp_path / "kept.txt").write_text("authored")

    entries, folders = walk(tmp_path)

    assert [entry.rel for entry in entries] == ["kept.txt"]
    assert generated not in folders


@pytest.mark.parametrize("label, end, defaults", [
    ("hidden entirely", "files never indexed", core.DEFAULT_IGNORED_DIRS),
    ("files never indexed", "mentioned, not descended", core.DEFAULT_IGNORED_FILES),
    ("mentioned, not descended", "(the folder is acknowledged", core.DEFAULT_OPAQUE_DIRS),
])
def test_quackignore_template_names_exactly_the_defaults(label, end, defaults):
    start = ROOT_QUACKIGNORE.index(f"{label} — ") + len(f"{label} — ")
    listed = ROOT_QUACKIGNORE[start:ROOT_QUACKIGNORE.index(end, start)]
    assert set(listed.replace("#", " ").replace(",", " ").split()) == defaults


@pytest.mark.parametrize("name", [
    "model.pt", "model.safetensors", "events.tfevents.123", "cache.duckdb",
    ".env", ".env.local", "font.bcmap",
    "a.ddb", "a.sqlite", "a.sqlite3", "a.db",
    "a.duckdb.wal", "a.duckdb-wal", "a.db-wal", "a.db-shm",
    "a.sqlite-wal", "a.sqlite3-shm", "a.ddb.wal",
])
def test_common_generated_file_is_ignored_by_default(tmp_path, name):
    (tmp_path / name).write_text("generated")
    (tmp_path / "kept.txt").write_text("authored")

    entries, _ = walk(tmp_path)

    assert [entry.rel for entry in entries] == ["kept.txt"]


def test_database_file_cannot_be_negated(tmp_path):
    (tmp_path / ".quackignore").write_text("!*.db\n")
    (tmp_path / "app.db").write_text("x")
    (tmp_path / "kept.txt").write_text("authored")

    entries, _ = walk(tmp_path)

    assert "app.db" not in {entry.rel for entry in entries}


def test_database_file_is_skipped_not_indexed_and_reported(tmp_path, capsys):
    import json

    from quack import catalog
    from quack.cli import main

    root = scaffold_root(str(tmp_path / "space"))
    (root / "note.md").write_text("alpha\n")
    (root / "cache.duckdb").write_bytes(b"\x00duck")
    reindex(str(root))

    _, rows = catalog.query("SELECT rel FROM files ORDER BY rel", explicit_root=str(root))
    assert "cache.duckdb" not in [r[0] for r in rows]
    assert pending_work(str(root)).skipped_by_rule == {"*.duckdb": 1}

    assert main(["info", "--root", str(root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["skipped_by_rule"] == {"*.duckdb": 1}

    assert main(["status", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "skipped by rule:" in out
    assert "*.duckdb: 1" in out


def test_root_gitignore_rules_are_honored(tmp_path):
    (tmp_path / ".gitignore").write_text("ignored.log\n")
    (tmp_path / "ignored.log").write_text("generated")
    (tmp_path / "kept.log").write_text("authored")

    entries, _ = walk(tmp_path)

    assert {entry.rel for entry in entries} == {".gitignore", "kept.log"}


def test_nested_repo_gitignore_is_scoped_to_its_folder(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / ".gitignore").write_text("ignored.log\n/cache\n")
    (repo / "ignored.log").write_text("generated")
    cache = repo / "cache"
    cache.mkdir()
    (cache / "artifact.txt").write_text("generated")
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "ignored.log").write_text("authored")

    entries, folders = walk(tmp_path)

    assert "repo/ignored.log" not in {entry.rel for entry in entries}
    assert repo / "cache" not in folders
    assert "sibling/ignored.log" in {entry.rel for entry in entries}


def test_walk_collects_skips_without_descending_ignored_folders(tmp_path):
    (tmp_path / "model.pt").write_text("weights")
    runs = tmp_path / ".runs"
    runs.mkdir()
    (runs / "one.log").write_text("one")
    (runs / "two.log").write_text("two")

    counts: Counter[str] = Counter()
    walk(tmp_path, skipped_out=counts)

    assert counts == {"*.pt": 1, ".runs": 1}


def test_light_reindex_persists_fresh_skip_counts(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    (root / "src").mkdir()
    (root / "src" / "m.py").write_text("x = 1\n")
    reindex(str(root))
    (root / "model.pt").write_text("weights")
    index_store.set_meta(root / "src", "m.py", "", ["hot"], "2026-01-01T00:00:00")  # tag-only edit: light path

    assert reindex(str(root))["catalog"] == "light"
    assert pending_work(str(root)).skipped_by_rule == {"*.pt": 1}


# ── end-to-end: negation actually un-ignores a file from the walk ─────────────

def test_negation_includes_file_in_index(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    logs = root / "logs"
    logs.mkdir()
    (logs / "debug.log").write_text("noise")
    (logs / "audit.log").write_text("important audit trail")

    # Ignore all .log files but re-include audit.log
    (root / ".quackignore").write_text("*.log\n!audit.log\n")
    result = reindex(str(root))

    # audit.log should be indexed; debug.log should not
    import duckdb
    db = root / ".quack" / "quack.duckdb"
    con = duckdb.connect(str(db), read_only=True)
    rels = {r[0] for r in con.execute("SELECT rel FROM files").fetchall()}
    con.close()

    assert "logs/audit.log" in rels
    assert "logs/debug.log" not in rels


def test_gitignore_excludes_file_from_index(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    (root / "generated").mkdir()
    (root / "generated" / "output.txt").write_text("generated")
    (root / ".gitignore").write_text("generated/\n")

    reindex(str(root))

    import duckdb
    db = root / ".quack" / "quack.duckdb"
    con = duckdb.connect(str(db), read_only=True)
    rels = {row[0] for row in con.execute("SELECT rel FROM files").fetchall()}
    con.close()

    assert "generated/output.txt" not in rels


def test_anchored_pattern_excludes_only_root_match(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    (root / "output").mkdir()
    (root / "output" / "generated.txt").write_text("generated")
    src = root / "src"
    src.mkdir()
    (src / "output").mkdir()
    (src / "output" / "helper.py").write_text("# helper")

    # /output should exclude the root-level output/ but NOT src/output/
    (root / ".quackignore").write_text("/output\n")
    reindex(str(root))

    import duckdb
    db = root / ".quack" / "quack.duckdb"
    con = duckdb.connect(str(db), read_only=True)
    rels = {r[0] for r in con.execute("SELECT rel FROM files").fetchall()}
    con.close()

    assert "output/generated.txt" not in rels
    assert "src/output/helper.py" in rels


def test_folder_search_hides_opaque_folders_by_default(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    vendored = root / "bower_components"
    vendored.mkdir()
    (vendored / "package.js").write_text("module.exports = {}")
    reindex(str(root))

    assert search_folders("bower_components", explicit_root=str(root)) == []
    hits = search_folders(
        "bower_components", explicit_root=str(root), include_ignored=True
    )
    assert [hit.folder for hit in hits] == ["bower_components"]


def _file_rels(root, query, **kw):
    return {h.entry.rel for h in search(query, explicit_root=str(root), expand=False, **kw)}


def test_file_search_hides_opaque_and_ignored_dirs(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    for d in ("src", "gen"):
        (root / d).mkdir(parents=True)
    (root / "src" / "zebra-src.txt").write_text("zebra")
    (root / "gen" / "zebra-gen.txt").write_text("zebra")
    reindex(str(root))

    # Ignore `gen` only after it was indexed: no reindex needed to hide it.
    (root / ".quackignore").write_text("gen\n")

    assert _file_rels(root, "zebra") == {"src/zebra-src.txt"}
    assert _file_rels(root, "zebra", include_ignored=True) == {
        "src/zebra-src.txt", "gen/zebra-gen.txt"
    }


def test_file_search_hides_newly_gitignored_path(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    (root / "tracked").mkdir()
    (root / "generated").mkdir()
    (root / "tracked" / "zebra-source.txt").write_text("zebra")
    (root / "generated" / "zebra-output.txt").write_text("zebra")
    reindex(str(root))

    # Query-time filtering hides an already-indexed path without reindexing.
    (root / ".gitignore").write_text("generated/\n")

    assert _file_rels(root, "zebra") == {"tracked/zebra-source.txt"}
    assert _file_rels(root, "zebra", include_ignored=True) == {
        "tracked/zebra-source.txt", "generated/zebra-output.txt"
    }


def test_file_search_hides_nested_ignored_paths(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    (root / "a" / "b" / "gen" / "deep").mkdir(parents=True)
    (root / "a" / "b" / "zebra-top.txt").write_text("zebra")
    (root / "a" / "b" / "gen" / "deep" / "zebra-deep.txt").write_text("zebra")
    reindex(str(root))
    (root / ".quackignore").write_text("gen\n")

    assert _file_rels(root, "zebra") == {"a/b/zebra-top.txt"}
    assert "a/b/gen/deep/zebra-deep.txt" in _file_rels(root, "zebra", include_ignored=True)
