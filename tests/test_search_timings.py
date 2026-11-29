"""Search stage timings: `--verbose` prints them, the last run is recorded, doctor flags slow stages."""

from quack import _duck, timings
from quack.cli import main
from quack.doctor import diagnose, format_report
from quack.indexer import reindex
from quack.scaffold import scaffold_root

STAGES = ["Opening catalog", "Searching structure", "Searching full text", "Searching embeddings", "Expanding related files", "Loading result metadata"]


def _space(tmp_path):
    root = scaffold_root(str(tmp_path / "space"))
    (root / "hexapod.md").write_text("hexapod viewer checkpoint\n")
    reindex(str(root))
    return root


def test_verbose_prints_every_stage_and_records_them(tmp_path, capsys, monkeypatch):
    root = _space(tmp_path)
    monkeypatch.setenv("QUACK_NO_ANIM", "1")
    assert main(["search", "hexapod", "viewer", "--root", str(root), "--verbose"]) == 0
    err = capsys.readouterr().err
    assert "# stage timings:" in err
    assert all(stage in err for stage in STAGES)
    query, recorded = timings.load(root)
    assert query == "hexapod viewer"
    assert list(recorded) == STAGES


def test_fts_verbose_prints_its_stage(tmp_path, capsys, monkeypatch):
    root = _space(tmp_path)
    monkeypatch.setenv("QUACK_NO_ANIM", "1")
    assert main(["search", "hexapod", "--fts", "--root", str(root), "-v"]) == 0
    assert "Searching full text" in capsys.readouterr().err


def test_doctor_warns_on_a_stage_over_two_seconds(tmp_path):
    root = _space(tmp_path)
    timings.save(root, "urdef hexapod", {"Searching structure": 0.1, "Searching full text": 3.5})
    report = diagnose(str(root))
    assert report.slow_stages == [("Searching full text", 3.5)]
    text = format_report(report)
    assert "Searching full text: 3.5s" in text
    assert f"{report.n_files:,} files" in text and "folders, catalog" in text


def test_doctor_is_quiet_when_stages_are_fast(tmp_path):
    root = _space(tmp_path)
    timings.save(root, "hexapod", {"Searching full text": 0.01})
    assert diagnose(str(root)).slow_stages == []
    assert "over 2s" not in format_report(diagnose(str(root)))


def test_paddling_line_carries_elapsed_seconds():
    frame = _duck._paddling_frame(0, "Searching full text", done=2, total=6, width=120, elapsed_seconds=12.34)
    assert "Searching full text (12.3s)" in frame


def test_clock_records_each_stage_once_closed():
    stages: dict[str, float] = {}
    clock = timings.Clock(stages)
    assert clock.start("first") == "first"
    clock.start("second")
    assert list(stages) == ["first"]
    clock.close()
    clock.close()
    assert list(stages) == ["first", "second"]
    assert all(seconds >= 0 for seconds in stages.values())
