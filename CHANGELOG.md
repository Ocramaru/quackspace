# Changelog

## Unreleased

- `quack status` and `quack info` count stale embeddings apart from missing ones, and `quack status` lists up to 10 paths per group (MAR-179).
- `quack update --yes` installs a newer release without the prompt, and the pip fallback runs through the current interpreter (MAR-180).
- `quack embed` names its scan and planning phases before the progress bar, counts the bar in queued items, prints one line when embeddings are up to date, and rebuilds a missing HNSW index on an up-to-date run (MAR-175).
- The managed `.gitignore` block skips rules the user's own lines already cover, ends with an end marker, and never takes in a user line next to it (MAR-163, MAR-370).
- `quack reindex` runs the `.gitignore` phase once per run, off the write path, and skips it entirely when `gitignore: false` (MAR-144).
- `quack search` hides hits under ignored or opaque directories, the indexer reads the root `.gitignore`, and `--include-ignored` (alias `--all`, MCP `include_ignored`) shows them (MAR-162).
- `quack reindex`, `diagram`, `describe` and `init` skip unwritable generated files, print one summary line, and list each path with `--verbose`.
- `quack search` scores full text from the query terms' postings instead of every row, indexes at most 64,000 body characters per file, ignores `.venv`, `venv`, `node_modules`, `.runs`, `dist`, `build` and model, event, database, `.env*` and `.bcmap` files by default, honors nested `.gitignore` files, reports per-rule skip counts in `quack status` and `quack info`, and prints stage timings with `--verbose`, which `quack doctor` checks (MAR-472).
