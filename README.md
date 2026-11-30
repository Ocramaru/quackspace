# quack

Quackspace is also my test bench for building software with my agents: OpenLoop rooms write the code, review it and open the PRs, and I steer and merge. A tool by agents, for agents.

A navigation layer over a local directory of files (notes, docs, code, configs, assets) that lets you waddle at supersonic speeds. LLMs find exactly what they need without scanning everything.

PyPI package: `quackspace` · command: `quack`

## Why it exists

LLMs are good at reading files once they find them. The hard part is knowing which files matter. `quack` solves that: it indexes your workspace into a DuckDB catalog with descriptions, tags, and a link graph, exposes it over MCP, and keeps a human-readable `QUACK.md` as a navigation anchor. Instead of dumping whole directories into context, you waddle straight to the right file with precise retrieval at the file level, graph neighbours pulled in as needed.

It works without AI, and it works without a single description: every file is indexed by name, path, content and links regardless, and well-known files (a `.gitignore`, a `tests/` folder) get a default description for free. Descriptions and tags are there for when you want to add them, by hand, from an assistant or from Markdown frontmatter.

## Quick start

```bash
# Install the quack CLI
curl -fsSL https://raw.githubusercontent.com/Ocramaru/quackspace/main/install.sh | bash

# Create a new workspace (or `quack init` to use the current folder).
# init scaffolds the space and runs the first index for you.
quack init my-workspace
cd my-workspace

# Connect an LLM (Claude Code, Kiro, ...) over MCP
quack mcp install

# After that, re-run this whenever files change
quack reindex
```

Prefer Python packaging? Python 3.11 to 3.14 on macOS or Linux:

```bash
uv tool install quackspace   # or: pipx install quackspace
```

## Two things to know

**`quack` (the package)** is the installed CLI and MCP server. It goes in your `PATH` and finds the right workspace by walking up for `.quack/`, just like `git` finds `.git`.

**`.quack/` (workspace state)** is a hidden folder at your workspace root. It holds the DuckDB catalog, the generated map and diagram, and your config. This is local to each workspace; the installed package is shared.

## How it works

A **Quack Space** is any directory you run `quack init` in. After that:

```
my-workspace/               <- the Quack Space root
├── .quack/
│   ├── config.yaml         settings: AI command, embeddings, index and search knobs
│   ├── map.yaml            GENERATED: folder tree with descriptions
│   ├── diagram.md          GENERATED: Mermaid link graph of the whole space
│   └── quack.duckdb        GENERATED: full catalog (files, tags, links, FTS, embeddings)
├── .quackignore            optional extra ignore patterns (dependency trees and
│                           large datasets are skipped automatically, see below)
├── QUACK.md                navigation anchor for LLMs (written once by init)
├── notes/  docs/  src/ ...   your actual files
│   ├── .index.yaml         descriptions + tags for this folder's children (reindex writes it, you may edit it)
│   └── _diagrams.md        GENERATED: link graph for this folder
└── ...
```

**Nothing is required by hand.** Point quack at a folder and `quack reindex` indexes every file, with or without descriptions. A file with none still gets found by name, path, content and links. If you do want descriptions or tags, a folder's `.index.yaml` is where they live: it has a `files:` section and a `directories:` section for that folder's direct children, quack fills in the derived fields (links, counts, mtimes), and whatever description or tags you write there are kept across every reindex. The same fields can come from other places, and the first one found wins: your `.index.yaml`, then a Markdown note's frontmatter, then a built-in default for well-known files and folders, then blank. You can also write them without opening the file: `quack describe`, an MCP `describe` call, or `quack generate` with an AI assistant. Re-run `quack reindex` after files change and the map, the catalog and the diagrams regenerate either way.

`quack reindex` is incremental: if nothing changed it exits early, if only tags or folder metadata changed it updates those rows in place, and if a file was added, removed or its text changed it rebuilds the catalog. It never overwrites what you wrote. Delete `.quack/quack.duckdb` and `reindex` brings it back, though embeddings live in that file and need `quack embed` again.

If the space sits in a git repo, quack adds a marked block to that `.gitignore` that ignores `.index.yaml`, `_diagrams.md`, `QUACK.md` and `.quack/`, so descriptions you author are not committed by default. Set `gitignore: false` in `.quack/config.yaml` (or pass `--no-gitignore` to `init`) to turn that off and commit them.

## Commands

```bash
quack init [dir]            # create & scaffold a new space, index it, then offer assistant setup
quack init --no-reindex     # scaffold only; tune .quackignore before indexing
quack init --no-gitignore   # scaffold without writing quack-managed .gitignore rules
quack init --no-diagrams    # scaffold with diagram generation turned off in config
quack init --dry-run        # show what init would write without changing files
quack reindex               # refresh what changed: folder indexes, map, catalog, diagrams
quack reindex --no-diagrams # skip diagrams this once
quack reindex --verbose     # also list each unwritable path it skipped
quack diagram               # regenerate only the Mermaid diagrams
quack status                # read-only: files needing reindex (new/modified/deleted) or embedding (missing/stale)
quack sync                  # reindex what changed, then refresh embeddings
quack info [--json]         # read-only stats: files, folders, size, top types, embedding state
quack map [folder]          # print the folder tree (--depth, --ext, --min-size, --folders-only)
quack search "terms"        # auto-hybrid: keyword + FTS + semantic + graph (top 5)
quack search "terms" --limit 30      # ask for more than the default 5 results
quack search "terms" --with-folders  # also match folders (hidden by default)
quack search "terms" --fts  # force BM25 full-text ranking (--semantic and --folders also force one tier)
quack search "terms" --include-ignored  # also show hits under ignored or opaque dirs (alias --all)
quack search "terms" --verbose       # print per-stage timings to stderr
quack sql "SELECT ..."      # query the catalog directly (--csv for CSV)
quack graph path a b        # shortest link path between two files
quack graph central         # most-linked files
quack graph clusters        # connected groups of files
quack describe PATH -d "..." -t tag,tag   # record a description for a file or folder, then reindex
quack generate              # AI: fill in missing descriptions, then reindex
quack generate --stale      # also refresh stale ones
quack embed                 # build or refresh semantic embeddings (works out of the box with the built-in hashed vectors)
quack embed init            # choose a stronger provider (Ollama recommended)
quack embed init --provider ollama --pull  # pull/use local nomic-embed-text
quack embed --rebuild       # drop the vectors and rebuild them
quack new "Title" -f folder -d "..." -t tag,tag   # new markdown note (folder defaults to projects)
quack doctor                # check broken links, missing/stale descriptions, MCP registration, slow searches
quack doctor --strict       # exit non-zero on a fault; --files or --mcp checks just one half
quack clean --dry-run       # show generated artifacts clean would remove
quack clean --diagrams      # remove only generated Mermaid diagrams
quack clean --catalog --map # remove only catalog + map
quack clean --all --yes     # full uninstall from the space: also deletes .index.yaml, QUACK.md, .quackignore, .quack/
quack setup                 # choose an AI assistant (or none)
quack mcp install           # write .mcp.json, then offer to register with Claude Code / Kiro (--yes, --project-only)
quack mcp status            # show where the server is registered
quack agent kiro install    # write a Kiro hook that reindexes on save
quack where                 # show workspace, state, package, and command paths
quack update                # check PyPI for a newer release and offer to install it (alias of upgrade)
quack update --yes          # install a newer release without asking
quack uninstall             # remove MCP registrations and the package, and optionally the workspace files
```

Root resolution order: `--root` → walk up for `.quack/` → `$QUACK_ROOT` → `$OBSIDIAN_VAULT`. If none resolves to a directory containing `.quack/`, the command tells you to run `quack init` or pass `--root`.

Fresh interactive `quack init` asks a couple setup questions before it writes: whether quack should manage generated-file `.gitignore` rules, and whether future `quack reindex` runs should generate Mermaid diagrams. After the first index it offers to pick an AI assistant and, on a brand-new config, to choose an embedding provider. Existing `.quack/config.yaml` files are preserved unless you pass an explicit flag.

Interactive `quack clean` shows a small menu for cleanup scope. In scripts it removes only derived artifacts (catalog, map, diagrams) unless you pass flags like `--diagrams`, `--catalog --map`, or `--all`, and `--all` also needs `--yes` since it deletes authored descriptions.

## What gets indexed

`reindex` walks the whole root, but skips three kinds of noise so the catalog stays about your actual work:

- **`.gitignore` and `.quackignore`**: one pattern per line, in gitignore style but not full git semantics. A pattern is matched against each file or dir name and its root-relative path (globs via fnmatch, e.g. `*.lock`), a leading `/` anchors it to the root, `!pattern` re-includes something, and the last matching rule wins. The root `.gitignore` is read first and the root `.quackignore` after it, so `.quackignore` can refine `.gitignore`. A `.gitignore` in a subfolder applies beneath that folder and is read after the root rules, so it wins there; only `.gitignore` is read in subfolders, never a nested `.quackignore`. `quack search` applies the root rules at query time, so a path ignored after it was indexed is hidden before the next reindex; `--include-ignored` shows it.
- **Built-in ignores**: `.venv`, `venv`, `node_modules`, `.runs`, `dist`, `build`, `.trash`, caches (`__pycache__`, `.mypy_cache`, `.cache`, …) and `.quack` are hidden entirely, as are `*.pt`, `*.safetensors`, `*.tfevents.*`, `*.duckdb`, `.env*` and `*.bcmap` files. A `!` rule cannot bring these back. Vendored trees and tool metadata (`site-packages`, `.tox`, `.git`, `.idea`, `.obsidian`, …) are recorded as folders (so an agent knows they exist) but never descended into; add your own with `index.opaque_dirs`. quack's own files (`.index.yaml`, `_diagrams.md`, `QUACK.md`, `.quackignore`, `.mcp.json`) are never indexed as content. No config needed. `quack status` and `quack info` count what each rule skipped at the last reindex.
- **Datasets (by size, not name)**: a folder with more files than `index.dataset_threshold` (default 10000, any type), or more than `index.dataset_ext_threshold` (default 500) files of one bulk-data type (`.npy`, `.png`, tensors, parquet…; extend the list with `index.dataset_extensions`), is recorded and tagged `dataset` but its files aren't indexed one by one, so a 200k-file data dump can't drown the catalog. Set either to `0` in `.quack/config.yaml` to disable.

## The catalog

`quack.duckdb` is a DuckDB database built by `reindex`. It's the queryable store for everything:

- **`files`**: name, rel path, folder, ext, description, tags, link counts, stale flag, size, body
- **`folders`**: folder, parent, description, file count, diagram, kind (`normal`, `opaque` or `dataset`)
- **`tags`**: name to tag index
- **`links`**: src, dst, dst_exists (edge list; multi-hop via recursive CTE)
- **BM25 full-text index** over name, description, and the first 64,000 characters of each text body. Each file is read up to `index.body_max_bytes` (1 MB) and stored in `files.body`; the full-text index only sees the first 64,000 characters of that. Binary files and non-text formats (images, archives, tensors…) contribute no body. A query scores only the postings of its own terms, so it stays fast on a large catalog. Set `index.store_body: false` in `.quack/config.yaml` and run `quack reindex` to leave `files.body` empty and limit catalog full-text search to names/descriptions.
- **Diagrams** are generated by the CLI's `quack reindex` by default when folder indexes change: `<folder>/_diagrams.md` per folder and `.quack/diagram.md` for the whole space (folders up to `index.diagram_max_depth`, default 3). Set `index.diagrams: false` in `.quack/config.yaml`, or run `quack reindex --no-diagrams` to skip them once. The MCP `reindex` tool does not regenerate them; run `quack diagram` for that.
- **`embeddings` / `folder_embeddings`**: separate vector spaces, built by `quack embed`. A new space is already configured with a free built-in provider (`quack embed text`, hashed word and character n-gram vectors, 256 dimensions, no model needed), so semantic search works with no setup, just less well than a real model. For a real model, `quack embed init` picks a provider. The recommended local setup is Ollama with `nomic-embed-text`; run `quack embed init --provider ollama --pull` and QuackSpace will skip the pull when the model is already installed. Interactive setup can offer to install Ollama, start `ollama serve`, and pull the model when needed. You can also choose `--provider custom --command "..."` with any command that prints a JSON array of floats. Files embed labeled path, name, folder, type, tags, links, description, and a bounded body (`embed.body_char_limit`, 4000 characters) for source and prose files. Data files (csv, logs, pdf, svg…) embed metadata only, and binary assets (images, archives, tensors…) get no vector unless you described them. Set `embed.include_body: false` in `.quack/config.yaml` to make all file embeddings metadata-only. Folders embed labeled path, description, type/tag rollups, and direct child names/descriptions. Re-running `quack embed` refreshes missing or stale vectors and prunes deleted paths; use `quack embed --rebuild` to recreate the vector cache from scratch.
- **DuckLake snapshots**: with `lake.enabled` (on by default), each reindex also snapshots the files and folders tables to Parquet under `.quack/lake_data/`, and tiers body text out of DuckDB when the catalog outgrows `lake.size_threshold_mb` or `lake.row_threshold`. Set `lake.enabled: false` to skip it.

```bash
quack sql "SELECT folder, count(*) FROM files GROUP BY folder"
quack sql "SELECT rel FROM files WHERE stale"              # descriptions to refresh
quack sql "SELECT src, dst FROM links WHERE NOT dst_exists"  # broken links
```

## LLM access (MCP)

`quack mcp install` writes `.mcp.json` at the workspace root (the auto-discover convention Claude Code and Kiro pick up), then offers to register with each installed client CLI, asking before it touches a global config. `--yes` registers without asking and `--project-only` writes just `.mcp.json`. The server itself is `quack-mcp` (also `quack mcp serve`), started by the client.

The MCP server exposes `map`, `search`, `file_meta`, `sql`, `graph_path`, `central`, `clusters` and `explain` (read-only) plus `describe`, `reindex` and `embed` (write). The parameters:

| Tool | Parameters |
|---|---|
| `map` | `parent`, `limit`, `depth`, `include_files`, `ext`, `min_size`, `max_size` |
| `search` | `query`, `limit`, `expand`, `include_ignored` |
| `file_meta` | `path_or_name` |
| `sql` | `query`, `row_limit` |
| `graph_path` | `src`, `dst` |
| `central` | `limit` |
| `clusters` | none |
| `describe` | `path`, `description`, `tags` |
| `reindex`, `embed`, `explain` | none |

`file_meta` returns a file's metadata and `absolute_path`, never its content, so reads flow through the host's own permission-checked tools. `explain` gives an agent a guided tour of the tools and next-step suggestions. Every result includes `root` so the LLM can construct absolute paths. Result sizes are capped (`search` 20, `sql` 200 rows, `central` 50) and the defaults come from the `defaults:` block in `config.yaml` (`search_limit` 10, `sql_row_limit` 50, `central_limit` 10) or from `--search-limit`, `--sql-row-limit` and `--central-limit` on `quack mcp install`. The CLI's `quack search` is separate and shows 5 unless you pass `--limit`.

**Seeding a repo an agent already knows:** point the MCP server at a codebase and ask the assistant to call `describe(path, description, tags)` for each file it understands, then `reindex()` once, then `embed()` if you use semantic search. No per-file model shell-out; the agent writes what it already knows, and the catalog becomes searchable.

## AI is optional

The AI does one thing: write short descriptions + tags for your files (`quack generate`). quack works fully without it, and without descriptions at all; add them by hand in `.index.yaml` or Markdown frontmatter if you want them.

- `quack setup` shows an arrow-key menu (kiro-cli, claude, a custom command, or "none") and writes the choice to `.quack/config.yaml`.
- `quack generate` fills missing descriptions, then reindexes. Without a configured assistant it explains and offers to run setup.
- Set `ai.skip: true` in `config.yaml` to permanently opt out; `generate` won't prompt again.
- Swap assistants by re-running `quack setup` or editing `ai.command` in `config.yaml` (use `{prompt}` placeholder, or omit to pipe on stdin).

## Keeping it in sync

Run `quack reindex` after files change, or `quack status` to see what is pending and `quack sync` to reindex it and refresh embeddings. Automation options:

- Git **pre-commit** hook: `quack doctor --strict --files && quack reindex`
- Obsidian **Shell Commands** plugin (run on vault save)
- A file-watcher pointed at the workspace root
- `quack agent kiro install`: writes a Kiro hook that reindexes on save

## Releasing

Quack uses uv-native packaging. CI runs `uv sync --locked --dev` and `uv run pytest tests`. The version comes from git tags (`uv-dynamic-versioning`), not from `pyproject.toml`. For mainline releases: tag the commit `vX.Y.Z` and push the tag. The `Publish release to PyPI` workflow builds, smoke-tests, and publishes via PyPI Trusted Publishing. CI runs the tests on Python 3.11 to 3.14.

For a local dev/beta wheel, set the version yourself, since `uv version --bump` refuses a dynamic version:

```bash
UV_DYNAMIC_VERSIONING_BYPASS=0.2.2.dev1 uv build --wheel   # any PEP 440 version above the last tag
uv tool install --force dist/quackspace-*.whl
```
