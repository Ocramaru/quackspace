"""Tests for quack.gitignore — managed .gitignore block logic."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from quack.core import IgnoreRuleset
from quack.gitignore import (
    BLOCK_FOOTER,
    BLOCK_HEADER,
    ensure_gitignore,
    remove_gitignore,
    _find_descendant_git_roots,
)


def _make_git_repo(path: Path) -> Path:
    """Create a minimal fake git repo at *path* and return it."""
    path.mkdir(parents=True, exist_ok=True)
    (path / ".git").mkdir()
    return path


def _make_quack_root(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / ".quack").mkdir()
    return path


# ---------------------------------------------------------------------------
# Self-ignoring state dir
# ---------------------------------------------------------------------------

def test_self_ignore_created(tmp_path):
    root = _make_quack_root(tmp_path / "space")
    summary = ensure_gitignore(root)
    self_ignore = root / ".quack" / ".gitignore"
    assert self_ignore.exists()
    assert self_ignore.read_text().strip() == "*"
    assert self_ignore in summary.updated
    assert summary.updated_count >= 1


def test_self_ignore_rewritten_if_wrong(tmp_path):
    root = _make_quack_root(tmp_path / "space")
    (root / ".quack" / ".gitignore").write_text("# old content\n")
    ensure_gitignore(root)
    assert (root / ".quack" / ".gitignore").read_text().strip() == "*"


# ---------------------------------------------------------------------------
# No git repo — no-op beyond self-ignore
# ---------------------------------------------------------------------------

def test_no_git_repo_no_gitignore_written(tmp_path):
    root = _make_quack_root(tmp_path / "space")
    ensure_gitignore(root)
    assert not (root / ".gitignore").exists()


# ---------------------------------------------------------------------------
# Fresh .gitignore written when not present
# ---------------------------------------------------------------------------

def test_creates_gitignore_when_absent(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    summary = ensure_gitignore(quack_root)

    gi = git_root / ".gitignore"
    assert gi.exists()
    content = gi.read_text()
    assert BLOCK_HEADER in content
    assert ".index.yaml" in content
    assert "_diagrams.md" in content
    assert "QUACK.md" in content
    assert ".quack/" in content
    assert gi in summary.updated
    assert git_root in summary.protected
    assert "protected 1 git repo" in summary.format(quack_root)


# ---------------------------------------------------------------------------
# Idempotency — re-running must not duplicate the block
# ---------------------------------------------------------------------------

def test_idempotent_on_repeated_calls(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    ensure_gitignore(quack_root)
    first = (git_root / ".gitignore").read_text()
    ensure_gitignore(quack_root)
    second = (git_root / ".gitignore").read_text()
    assert first == second
    assert first.count(BLOCK_HEADER) == 1


# ---------------------------------------------------------------------------
# Existing .gitignore — user lines are preserved
# ---------------------------------------------------------------------------

def test_user_lines_preserved(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text("*.pyc\n__pycache__/\n")
    ensure_gitignore(quack_root)
    content = gi.read_text()
    assert "*.pyc" in content
    assert "__pycache__/" in content
    assert BLOCK_HEADER in content


def test_header_mention_in_user_comment_is_preserved(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    user_content = f"# docs mention {BLOCK_HEADER}\n*.log\n"
    gi.write_text(user_content)

    ensure_gitignore(quack_root)

    assert gi.read_text().startswith(user_content)


def test_block_refreshed_in_place(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    # Legacy block, written before BLOCK_FOOTER existed: tree patterns only.
    gi.write_text(
        "*.pyc\n"
        f"\n{BLOCK_HEADER}\n"
        ".index.yaml\n"
        "_diagrams.md\n"
        "\n"
        "*.log\n"
    )
    ensure_gitignore(quack_root)
    content = gi.read_text()
    assert ".index.yaml" in content
    assert "QUACK.md" in content
    assert ".quack/" in content
    assert BLOCK_FOOTER in content
    assert "*.pyc" in content
    assert "*.log" in content
    assert content.count(BLOCK_HEADER) == 1


def test_legacy_block_does_not_swallow_unseparated_user_line(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text(f"{BLOCK_HEADER}\n.index.yaml\n_diagrams.md\nQUACK.md\n.quack/\nwandb/\n")
    ensure_gitignore(quack_root)
    content = gi.read_text()
    assert "wandb/" in content.splitlines()
    assert BLOCK_FOOTER in content


def test_block_with_footer_never_swallows_trailing_line(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    ensure_gitignore(quack_root)
    with gi.open("a") as handle:
        handle.write("wandb/\n")
    ensure_gitignore(quack_root)
    assert "wandb/" in gi.read_text().splitlines()


def test_block_collapses_duplicate_managed_rules(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text(f"*.pyc\n\n{BLOCK_HEADER}\n.index.yaml\n.index.yaml\n_diagrams.md\n\n*.log\n")
    ensure_gitignore(quack_root)
    content = gi.read_text()
    assert content.count(BLOCK_HEADER) == 1
    assert content.count(".index.yaml") == 1
    assert content.index("*.pyc") < content.index("*.log")


# ---------------------------------------------------------------------------
# Quack root is a subdirectory of the git root
# ---------------------------------------------------------------------------

def test_subdirectory_quack_root(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root / "notes")
    ensure_gitignore(quack_root)
    content = (git_root / ".gitignore").read_text()
    assert "notes/QUACK.md" in content
    assert "notes/.quack/" in content
    # Tree-wide patterns have no prefix.
    assert ".index.yaml" in content
    assert "_diagrams.md" in content


# ---------------------------------------------------------------------------
# Opt-out via config.yaml
# ---------------------------------------------------------------------------

def test_opt_out_skips_gitignore(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    (quack_root / ".quack" / "config.yaml").write_text(
        yaml.safe_dump({"gitignore": False})
    )
    ensure_gitignore(quack_root)
    assert not (git_root / ".gitignore").exists()


def test_explicit_opt_in_writes_block(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    (quack_root / ".quack" / "config.yaml").write_text(
        yaml.safe_dump({"gitignore": True})
    )
    ensure_gitignore(quack_root)
    assert (git_root / ".gitignore").exists()


# ---------------------------------------------------------------------------
# git status clean after scaffold + reindex
# ---------------------------------------------------------------------------

def test_scaffold_leaves_no_quack_artifacts_in_git_status(tmp_path):
    """After scaffold_root, quack state dir should be self-ignoring."""
    import subprocess

    git_root = tmp_path / "repo"
    git_root.mkdir()
    subprocess.run(["git", "init", str(git_root)], check=True, capture_output=True)

    from quack.scaffold import scaffold_root

    scaffold_root(str(git_root))

    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=git_root,
        capture_output=True,
        text=True,
    )
    lines = [ln for ln in result.stdout.splitlines() if ".quack/" in ln]
    assert not lines, f"Unexpected quack state in git status: {result.stdout}"


def test_scaffold_reports_progress_and_gitignore_summary(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    calls: list[tuple[int, int, str]] = []
    summaries = []

    from quack.scaffold import scaffold_root

    root = scaffold_root(
        str(git_root),
        progress=lambda done, total, message: calls.append((done, total, message)),
        gitignore_summary=summaries,
    )

    assert root == git_root.resolve()
    assert calls[0] == (0, 5, "Preparing space")
    assert (3, 5, "Managing gitignore") in calls
    assert calls[-1] == (5, 5, "Scaffolded space")
    assert len(summaries) == 1
    assert root in summaries[0].protected
    assert "protected" in summaries[0].format(root)


# ---------------------------------------------------------------------------
# Nested git repos — managed block applied to each (GH#11)
# ---------------------------------------------------------------------------

def test_find_descendant_git_roots(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    alpha = quack_root / "projects" / "alpha"
    beta = quack_root / "projects" / "beta"
    _make_git_repo(alpha)
    _make_git_repo(beta)

    found = _find_descendant_git_roots(quack_root)
    assert set(found) == {alpha, beta}


def test_find_descendant_git_roots_skips_configured_ignored_dirs(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    visible = _make_git_repo(quack_root / "projects" / "visible")
    hidden = _make_git_repo(quack_root / "node_modules" / "hidden")

    found, scanned, skipped = _find_descendant_git_roots(
        quack_root,
        patterns=IgnoreRuleset.build({"node_modules"}, []),
        with_stats=True,
    )

    assert found == [visible]
    assert hidden not in found
    assert scanned >= 2
    assert skipped >= 1


def test_ensure_gitignore_uses_quackignore_for_scan_pruning(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    visible = _make_git_repo(quack_root / "projects" / "visible")
    hidden = _make_git_repo(quack_root / "node_modules" / "hidden")
    (quack_root / ".quackignore").write_text("node_modules\n")

    summary = ensure_gitignore(quack_root)

    assert visible in summary.protected
    assert hidden not in summary.protected
    assert summary.skipped_dirs >= 1


def test_nested_git_repos_get_managed_block(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    alpha = _make_git_repo(quack_root / "projects" / "alpha")
    beta = _make_git_repo(quack_root / "projects" / "beta")
    summary = ensure_gitignore(quack_root)

    for repo in (alpha, beta):
        content = (repo / ".gitignore").read_text()
        assert BLOCK_HEADER in content
        assert "_diagrams.md" in content
        # Nested repos should not contain QUACK.md or .quack/ patterns.
        assert "QUACK.md" not in content
        assert ".quack/" not in content
    assert {alpha, beta}.issubset(set(summary.protected))
    assert summary.updated_count >= 3  # .quack/.gitignore + two nested repos


def test_nested_git_repo_block_idempotent(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    alpha = _make_git_repo(quack_root / "projects" / "alpha")
    ensure_gitignore(quack_root)
    first = (alpha / ".gitignore").read_text()
    ensure_gitignore(quack_root)
    second = (alpha / ".gitignore").read_text()
    assert first == second
    assert first.count(BLOCK_HEADER) == 1


def test_nested_git_repo_preserves_user_lines(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    alpha = _make_git_repo(quack_root / "projects" / "alpha")
    (alpha / ".gitignore").write_text("*.log\nbuild/\n")
    ensure_gitignore(quack_root)
    content = (alpha / ".gitignore").read_text()
    assert "*.log" in content
    assert "build/" in content
    assert BLOCK_HEADER in content


def test_quack_root_not_in_git_nested_repos_still_get_block(tmp_path):
    """Quack root outside any git repo: nested repos still get the block."""
    quack_root = _make_quack_root(tmp_path / "space")  # no parent .git
    alpha = _make_git_repo(quack_root / "projects" / "alpha")
    ensure_gitignore(quack_root)
    content = (alpha / ".gitignore").read_text()
    assert BLOCK_HEADER in content
    assert "_diagrams.md" in content


def test_opt_out_skips_nested_repos(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    alpha = _make_git_repo(quack_root / "projects" / "alpha")
    (quack_root / ".quack" / "config.yaml").write_text(
        yaml.safe_dump({"gitignore": False})
    )
    summary = ensure_gitignore(quack_root)
    assert not (alpha / ".gitignore").exists()
    assert not (quack_root / ".quack" / ".gitignore").exists()
    assert summary.opted_out is True
    assert "gitignore: false" in summary.format(quack_root)


# ---------------------------------------------------------------------------
# Skip patterns the user's own rules already cover (MAR-163)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("existing", [".index.yaml", "**/.index.yaml"])
def test_existing_index_rule_not_duplicated(tmp_path, existing):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text(f"{existing}\n")
    ensure_gitignore(quack_root)
    content = gi.read_text()
    assert content.count(".index.yaml") == 1
    assert "_diagrams.md" in content
    assert BLOCK_HEADER in content
    first = content
    ensure_gitignore(quack_root)
    assert gi.read_text() == first


def test_existing_diagrams_rule_not_duplicated(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text("*.pyc\n_diagrams.md\n")
    ensure_gitignore(quack_root)
    content = gi.read_text()
    assert content.count("_diagrams.md") == 1
    assert ".index.yaml" in content
    assert "*.pyc" in content
    first = content
    ensure_gitignore(quack_root)
    assert gi.read_text() == first


def test_nested_repo_existing_rules_not_duplicated(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    alpha = _make_git_repo(quack_root / "projects" / "alpha")
    gi = alpha / ".gitignore"
    gi.write_text(".index.yaml\n_diagrams.md\n")
    ensure_gitignore(quack_root)
    expected = f".index.yaml\n_diagrams.md\n\n{BLOCK_HEADER}\n{BLOCK_FOOTER}\n"
    assert gi.read_text() == expected
    ensure_gitignore(quack_root)
    assert gi.read_text() == expected


def test_all_covered_root_repo_keeps_empty_managed_block(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text(".index.yaml\n_diagrams.md\nQUACK.md\n.quack/\n")
    ensure_gitignore(quack_root)
    lines = gi.read_text().splitlines()
    assert lines[-2:] == [BLOCK_HEADER, BLOCK_FOOTER]


def test_block_survives_when_rules_become_covered(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    ensure_gitignore(quack_root)
    gi.write_text(".index.yaml\n_diagrams.md\nQUACK.md\n.quack/\n" + gi.read_text())
    ensure_gitignore(quack_root)
    content = gi.read_text()
    assert BLOCK_HEADER in content and BLOCK_FOOTER in content
    assert content.count(".index.yaml") == 1
    # a user line added after the empty block is never swallowed by it
    gi.write_text(content + "later.txt\n")
    ensure_gitignore(quack_root)
    assert "later.txt" in gi.read_text().splitlines()
    assert remove_gitignore(quack_root)
    assert "later.txt" in gi.read_text().splitlines()
    assert BLOCK_HEADER not in gi.read_text()


def test_nested_all_covered_keeps_empty_managed_block(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    alpha = _make_git_repo(quack_root / "projects" / "alpha")
    gi = alpha / ".gitignore"
    gi.write_text("**/.index.yaml\n**/_diagrams.md\n")
    ensure_gitignore(quack_root)
    assert gi.read_text().splitlines()[-2:] == [BLOCK_HEADER, BLOCK_FOOTER]


def test_nested_root_anchored_rule_does_not_count(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    alpha = _make_git_repo(quack_root / "projects" / "alpha")
    gi = alpha / ".gitignore"
    gi.write_text("/.index.yaml\n/_diagrams.md\n")
    ensure_gitignore(quack_root)
    lines = gi.read_text().splitlines()
    assert ".index.yaml" in lines and "_diagrams.md" in lines


def test_nested_repo_partial_existing_rule(tmp_path):
    quack_root = _make_quack_root(tmp_path / "space")
    alpha = _make_git_repo(quack_root / "projects" / "alpha")
    gi = alpha / ".gitignore"
    gi.write_text("build/\n.index.yaml\n")
    ensure_gitignore(quack_root)
    content = gi.read_text()
    assert content.count(".index.yaml") == 1
    assert content.count("_diagrams.md") == 1
    assert "build/" in content


def test_stale_managed_duplicate_removed_when_user_adds_rule(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    ensure_gitignore(quack_root)
    gi.write_text(".index.yaml\n" + gi.read_text())
    ensure_gitignore(quack_root)
    assert gi.read_text().count(".index.yaml") == 1


def test_leading_space_rule_is_not_treated_as_existing(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text(" .index.yaml\n")
    ensure_gitignore(quack_root)
    lines = gi.read_text().splitlines()
    assert ".index.yaml" in lines
    assert " .index.yaml" in lines


def test_trailing_space_rule_still_counts_as_existing(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text(".index.yaml  \n")
    ensure_gitignore(quack_root)
    assert gi.read_text().count(".index.yaml") == 1


@pytest.mark.parametrize("existing", ["/.index.yaml", "/_diagrams.md"])
def test_root_anchored_rule_does_not_count_as_existing(tmp_path, existing):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text(f"{existing}\n")
    ensure_gitignore(quack_root)
    lines = gi.read_text().splitlines()
    assert existing in lines
    assert existing[1:] in lines


def test_double_star_diagrams_rule_counts_as_existing(tmp_path):
    git_root = _make_git_repo(tmp_path / "repo")
    quack_root = _make_quack_root(git_root)
    gi = git_root / ".gitignore"
    gi.write_text("**/_diagrams.md\n")
    ensure_gitignore(quack_root)
    assert gi.read_text().count("_diagrams.md") == 1


# ---------------------------------------------------------------------------
# Reindex runs the gitignore phase once, off the per-folder write path (MAR-144)
# ---------------------------------------------------------------------------

def _spy_gitignore_phase(monkeypatch):
    """Count calls into the gitignore phase and its filesystem helpers."""
    import threading

    import quack.gitignore as gitignore_module
    import quack.indexer as indexer_module

    calls = {"enabled": 0, "phase": [], "git_root": 0, "descendants": 0, "apply": 0}

    def counting(name, real):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return real(*args, **kwargs)
        return wrapper

    real_phase = indexer_module.ensure_gitignore

    def phase(*args, **kwargs):
        calls["phase"].append(threading.current_thread().name)
        return real_phase(*args, **kwargs)

    monkeypatch.setattr(indexer_module, "gitignore_enabled", counting("enabled", indexer_module.gitignore_enabled))
    monkeypatch.setattr(indexer_module, "ensure_gitignore", phase)
    monkeypatch.setattr(gitignore_module, "_find_git_root", counting("git_root", gitignore_module._find_git_root))
    monkeypatch.setattr(
        gitignore_module, "_find_descendant_git_roots",
        counting("descendants", gitignore_module._find_descendant_git_roots),
    )
    monkeypatch.setattr(gitignore_module, "_apply_block", counting("apply", gitignore_module._apply_block))
    return calls


def _space_in_repo(tmp_path: Path, manage_gitignore: bool) -> tuple[Path, Path, Path]:
    from quack.scaffold import scaffold_root

    git_root = _make_git_repo(tmp_path / "repo")
    root = scaffold_root(str(git_root / "space"), manage_gitignore=manage_gitignore)
    nested = _make_git_repo(root / "projects" / "nested")
    for folder in ("projects", "projects/nested", "resources"):
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / "note.md").write_text(f"# {folder}\n\nbody\n")
    return git_root, root, nested


def test_reindex_gitignore_false_does_no_gitignore_work(tmp_path, monkeypatch):
    from quack.indexer import reindex

    git_root, root, nested = _space_in_repo(tmp_path, manage_gitignore=False)
    calls = _spy_gitignore_phase(monkeypatch)

    summary = reindex(str(root))

    assert summary["catalog"] == "full"
    assert calls["enabled"] == 1
    assert len(calls["phase"]) == 1
    assert calls["git_root"] == calls["descendants"] == calls["apply"] == 0
    assert not (git_root / ".gitignore").exists()
    assert not (nested / ".gitignore").exists()
    assert not (root / ".quack" / ".gitignore").exists()


def test_reindex_runs_gitignore_phase_once_off_main_thread(tmp_path, monkeypatch):
    from quack.indexer import reindex

    git_root, root, nested = _space_in_repo(tmp_path, manage_gitignore=True)
    calls = _spy_gitignore_phase(monkeypatch)

    summary = reindex(str(root))

    assert summary["folder_indexes"] >= 3  # several folders written, still one phase
    assert calls["enabled"] == 1
    assert len(calls["phase"]) == 1
    assert calls["phase"][0].startswith("quack-gitignore")
    assert calls["git_root"] == 1
    assert calls["descendants"] == 1
    assert BLOCK_HEADER in (git_root / ".gitignore").read_text()
    assert BLOCK_HEADER in (nested / ".gitignore").read_text()


def test_reindex_noop_runs_gitignore_phase_once(tmp_path, monkeypatch):
    from quack.indexer import reindex

    _, root, _ = _space_in_repo(tmp_path, manage_gitignore=True)
    reindex(str(root))
    reindex(str(root))  # settle mtimes of any .gitignore written by the first run
    calls = _spy_gitignore_phase(monkeypatch)

    summary = reindex(str(root))

    assert summary["catalog"] == "skipped"
    assert calls["enabled"] == 1
    assert calls["phase"] == ["MainThread"]
    assert calls["git_root"] == 1


def test_reindex_catalogs_gitignore_after_managed_block_is_written(tmp_path):
    from quack import catalog
    from quack.core import Space
    from quack.indexer import reindex
    from quack.scaffold import scaffold_root

    root = scaffold_root(str(_make_git_repo(tmp_path / "space")), manage_gitignore=True)
    gitignore = root / ".gitignore"
    gitignore.write_text("*.pyc\n")

    summary = reindex(str(root))

    disk_entry = Space.load(str(root)).by_rel[".gitignore"]
    _, rows = catalog.query(
        "SELECT body, file_modified, size FROM files WHERE rel = '.gitignore'",
        explicit_root=str(root),
    )
    assert summary["catalog"] == "full"
    assert BLOCK_HEADER in gitignore.read_text()
    assert rows == [(disk_entry.body, disk_entry.modified, disk_entry.size)]
