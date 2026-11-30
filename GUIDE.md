# quack, AI navigation guide

quack is a meta layer over a directory of your work — any files: notes, docs,
code, configs, assets. Built for cheap, precise AI retrieval. **Read only what
you need, in this order, never scan the whole tree.**

## Source of truth

Every file is indexed by name, path, content and links. The authored metadata
for every folder's **direct children** lives in its **editable**
`.index.yaml`: a `files:` section
(`description` + `tags`; `links` derived from `[[wikilinks]]`) and a
`directories:` section describing its immediate subfolders. A folder is
described by its *parent's* index, the same way a file is. `quack reindex`
writes one `.index.yaml` per folder, including folders that contain only
subfolders, and the root (a folder with nothing in it gets none).

Well-known files and folders (`.gitignore`, `*.py`, `tests/`, `docs/`) get an
instant **recognition default** description with no AI call. Precedence is
authored `.index.yaml` → Markdown frontmatter → recognition default → blank.
Recognition defaults are non-sticky (blank `described_at`), so they re-derive
each reindex and are freely overridden by `describe`/`generate`.

`quack reindex` merges: authored descriptions/tags carry across, and it
refreshes the derived fields and the artifacts below (it is incremental: it
skips work when nothing changed). Never hand-edit the generated ones:

| Artifact | Scope | Use it to… |
|---|---|---|
| `.quack/map.yaml` | global nested tree | decide **which folder** is relevant |
| `<folder>/.index.yaml` | one per folder: `files:` + `directories:`; description/tags are yours, the rest is derived | read, then pick the **1-3 children** that match |
| `.quack/quack.duckdb` | the catalog (files, folders, tags, links, FTS, embeddings) | **search** metadata and pull only the related slice |
| `.quack/diagram.md` + `<folder>/_diagrams.md` | Mermaid | **visualise** the link graph |

To add a description or tags, edit a folder's `.index.yaml` (only `description`
and `tags`) or use `quack describe`; everything else is generated. The managed `.gitignore` block ignores
`.index.yaml`, so authored descriptions are not committed unless `gitignore:
false` is set in `.quack/config.yaml`.

## Drill-down (the whole trick)

1. Read this file + `.quack/map.yaml` (tiny, one line per folder). Choose folder(s).
2. Read that folder's `.index.yaml`. Choose the files that match the query.
3. Read those files. To pull adjacent context, query the catalog instead of
   loading the whole graph, it returns only the slice you need:
   - `quack search "<terms>"` auto-hybrid ranks files (keyword + FTS + semantic
     if available) and adds their graph neighbours. `--fts`/`--semantic` force
     a single tier. Returns the top 5 by default and prints how to ask for more
     (`--limit N`); folders are hidden unless you pass `--with-folders`.
   - `quack sql "<SQL>"` queries the catalog directly. Tables: `files`
     (name, rel, folder, ext, description, tags_csv, n_links, n_inbound,
     is_orphan, is_binary, file_modified, described_at, stale, size, body),
     `folders(folder, parent, description, n_files, diagram, described_at, kind)`
     (`kind` is `normal`, `opaque` or `dataset`)
     — the direct subfolders of X are `WHERE parent = 'X'` (root is `''`) —
     `tags(name, tag)`, `links(src, dst, dst_exists)`.

With `--with-folders`, `quack search` also routes *where/which-folder* questions
to folder-level results (the `folders` list), kept separate from file hits and
hidden by default. With embeddings
built (`quack embed`), files and folders have their own vector spaces
(`embeddings` and `folder_embeddings`) so the two never blend.

The graph lives in the catalog's `links` table; multi-hop traversal is a
recursive CTE behind `quack search` and `quack graph`, so you never load the
entire graph to find a few neighbours. Read cost scales with *relevance*.

## Conventions

- Folders are lowercase, topic-based. Add a folder freely; `reindex` discovers it.
- A folder's description resolves: parent `.index.yaml` `directories:` (authored)
  → that folder's `.folder.md` frontmatter → folder recognition default → blank.
  Author one by editing the parent's `directories:` section, with
  `quack describe <folder> -d "…"`, or over MCP call `describe` then `reindex`.
- Ignore patterns live in `.quackignore` at the root, read after the root
  `.gitignore` (a `.gitignore` in a subfolder applies beneath it, read last;
  nested `.quackignore` files are not read). One gitignore-style pattern per
  line, matched against each file/dir name **and** its root-relative path
  (globs via fnmatch, e.g. `*.lock`); `/pattern` anchors to the root, `!pattern`
  re-includes, the last match wins. Built-ins are automatic and cannot be
  negated: `.quack`, `.trash`, `.venv`, `venv`, `node_modules`, `.runs`, `dist`,
  `build` and caches (`__pycache__`, `.mypy_cache`, …) are hidden entirely, as
  are model, event, database, `.env*` and `.bcmap` files. Vendored and tool
  folders (`site-packages`, `.tox`, `.eggs`, `.git`, `.obsidian`, `.idea`, …;
  add more with `index.opaque_dirs`) are **mentioned** as folders but their
  contents are not indexed.
- Datasets are detected by size, not name: a folder with more files than
  `index.dataset_threshold` (any type), or more than `index.dataset_ext_threshold`
  files of one bulk-data type (`.npy`, `.png`, tensors…), is recorded and tagged
  `dataset` but its files aren't indexed — so a 200k-file data dump can't drown
  the catalog. Tune or disable (set `0`) both in `.quack/config.yaml`.
- Data files (csv, tsv, jsonl, ndjson, parquet, arrow, feather) are recognized
  by name, with a default description and tags, and never read; database files
  are ignored.
- Author metadata by editing a folder's `.index.yaml`, or let the
  assistant classify it: `quack generate` writes a description + tags for every
  file missing one (`--stale` also refreshes ones whose file changed since).
- Already know the repo? Record it directly with `quack describe PATH -d "…"
  -t tag,tag`, or — over MCP — call `describe(path, description, tags)` for each
  file then `reindex()` once. No per-file model call; you write what you know.
- New Markdown note: `quack new "Title" -f folder -d "..." -t tag,tag`.
- After any structural change run `quack reindex` (the CLI also refreshes
  diagrams; the MCP `reindex` tool does not, run `quack diagram` for those, and
  `embed()` or `quack embed` to refresh semantic search).
- `quack status` is a read-only check: it lists files that need a reindex (new,
  modified, deleted) and files that need re-embedding (no vector, or a stale one),
  up to 10 paths per group, and how many paths each ignore rule skipped at the
  last reindex. `quack sync` applies the fixes.
- `quack doctor` reports broken wikilinks (the only hard fault), plus missing or
  stale descriptions (informational), and warns when a stage of the last `quack search` took
  over 2 s. `quack search --verbose` prints every stage's time.
