"""Full-text query: candidate-first BM25 matches match_bm25 and stays fast at 300k rows."""
import time

import duckdb

from quack import catalog

WORDS = [f"w{index}" for index in range(5000)] + ["hexapod", "viewer", "checkpoint", "urdef"]


def _shadow(rows: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("CREATE TABLE _fts_shadow(name VARCHAR, rel VARCHAR, description VARCHAR, body VARCHAR)")
    con.execute(
        f"""INSERT INTO _fts_shadow SELECT 'n' || i, 'd/' || i || '.py', 'desc ' || i,
            (SELECT string_agg(word, ' ') FROM (
                SELECT list_extract(?, 1 + (hash(i * 31 + j) % {len(WORDS)})::INT) AS word FROM range(40) t(j)))
            FROM range({rows}) r(i)""",
        [WORDS],
    )
    catalog._build_fts(con)
    return con


def test_scores_match_match_bm25():
    con = _shadow(2000)
    query = "hexapod viewer checkpoint w12"
    expected = con.execute(
        "SELECT rel, score FROM (SELECT rel, fts_main__fts_shadow.match_bm25(rel, ?) AS score FROM _fts_shadow) "
        "WHERE score IS NOT NULL ORDER BY score DESC, rel LIMIT 10",
        [query],
    ).fetchall()
    actual = [(rel, score) for rel, _name, _description, score in catalog._fts_query(con, query, 10)]
    assert [rel for rel, _ in actual] == [rel for rel, _ in expected]
    assert all(abs(got[1] - want[1]) < 1e-9 for got, want in zip(actual, expected))


def test_no_match_returns_nothing():
    con = _shadow(200)
    assert catalog._fts_query(con, "zzzunknownterm", 10) == []


def test_query_under_100ms_at_300k_rows():
    con = _shadow(300_000)
    catalog._fts_query(con, "urdef hexapod viewer checkpoint", 10)  # warm the extension
    start = time.perf_counter()
    rows = catalog._fts_query(con, "urdef hexapod viewer checkpoint", 10)
    elapsed_seconds = time.perf_counter() - start
    assert len(rows) == 10
    assert elapsed_seconds < 0.1, elapsed_seconds
