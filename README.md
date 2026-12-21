# shadowshelf

Differential converter from local document libraries (currently the Zotero
library at `/mnt/d/val/note/zotero`) to a high-quality Markdown mirror at
`/mnt/d/val/note/shadowshelf`. Conversion can run locally on CPU with Docling
or on the configured remote GPU server via `push`/`pull`.

## Installation and running

`shadowshelf` is a [uv](https://docs.astral.sh/uv/) project with a `shadowshelf`
console entrypoint. There are two supported ways to run it.

### Locally from the repository (development)

```sh
cd /mnt/d/val/note/shadowshelf-git/shadowshelf
uv run shadowshelf --help
uv run shadowshelf status
uv run shadowshelf update --quiet
```

`uv run` creates/uses the repository-local `.venv`, installs the project
dependencies (including Docling and PyYAML), and runs the `shadowshelf` entry
point. For tests:

```sh
uv run python -m unittest discover -s tests -v
```

### Installed as a user tool

```sh
uv tool install "git+https://github.com/JakeI/shadowshelf.git"
shadowshelf --help
shadowshelf status
```

Upgrade later with `uv tool upgrade shadowshelf` (or rerun `uv tool install
--force "git+https://github.com/JakeI/shadowshelf.git"`). The tool installation
reads the same configuration file as a repository checkout, so it can be run
from any directory. No separate wrapper script is needed.

## Configuration

The actual configuration lives outside the code repository at
`/home/dm5635/conf/shadowshelf/shadowshelf.yml`. `~/conf/install.sh` links it
into the default location `~/.config/shadowshelf/config.yml`, which
`shadowshelf` reads by default (or `$XDG_CONFIG_HOME/shadowshelf/config.yml`
when `XDG_CONFIG_HOME` is set). Use `--config PATH` or `SHADOWSHELF_CONFIG` to
select another file.

The default configuration uses:

- Zotero source (read-only): `/mnt/d/val/note/zotero`
- mirror root: `/mnt/d/val/note/shadowshelf`
- searchable data: `/mnt/d/val/note/shadowshelf/data`
- Zotero documents: `/mnt/d/val/note/shadowshelf/data/zotero`
- state/transient chunks: `/mnt/d/val/note/shadowshelf/state`
- remote server: `filmcutter`, root `C:/Users/dm5635/shadowshelf`, venv Python
  `C:/Users/dm5635/shadowshelf/.venv/Scripts/python.exe`

The remote section only names the SSH host (`host: filmcutter`). No port is
configured in `shadowshelf.yml`; `ssh` and `scp` resolve the host's port and
other connection settings from your normal `~/.ssh/config` entry (and fall
back to port 22 if none is specified there).

## What it produces

All searchable outputs live under `/mnt/d/val/note/shadowshelf/data/`:

- `zotero/<citekey>.md` — one Docling Markdown file per Zotero PDF
  attachment (YAML metadata frontmatter + layout-aware Markdown, LaTeX
  equations, Markdown tables, `<!-- page break -->` markers, and figure links
  such as `![Figure p. 4](assets/<citekey>/fig-p0004-001.png)`). Extra PDFs
  for the same Zotero item get a `-<attachmentkey>` filename suffix.
- `zotero/assets/<citekey>/` — extracted figure crops as PNGs with stable
  page-based names (`fig-p0004-001.png`). Each figure block also carries a
  metadata comment such as
  `<!-- figure: id=fig-p0004-001 page=4 image=fig-p0004-001.png ocr=fig-p0004-001.txt -->`.
  When Tesseract OCR finds text in a figure, a sidecar `.txt` file sits next to
  the PNG so figure text is searchable with `rg` without bloating the main
  Markdown.
- `library.bib` — BibTeX metadata for all bibliographic items.
- `index.tsv` — searchable TSV index of PDF Markdown files and metadata.
- `README.md` — short usage note in the generated mirror.

Updater state lives inside the mirror under
`/mnt/d/val/note/shadowshelf/state/`: a small SQLite metadata database
(`state.sqlite`), temporary per-document chunk caches (`chunks/`, deleted after
assembly), the update lock, worker logs (and worker temp files under `tmp/`).
Full document bodies are not duplicated in state. Remote temporary artefacts
(incoming PDFs/manifests, job chunks, completed outputs awaiting pull, logs,
temp files) stay inside the configured remote root and are cleaned up as jobs
complete or are acknowledged.

OpenCode agents are allowed to search and read the mirror, but the mirror is
configured read-only for agents. Refresh it through the updater (`uv run
shadowshelf ...` in the repository or `shadowshelf ...` when installed as a
tool).

## Extraction pipeline

PDF conversion uses the Docling standard pipeline both locally and remotely:

- layout detection and reading order;
- accurate TableFormer table structure reconstruction;
- Tesseract CLI OCR (`eng+deu` by default) with broken/rasterized text-layer
  replacement;
- CodeFormulaV2 local formula enrichment to LaTeX (`$$...$$`);
- heading hierarchy inference;
- figure crop extraction to PNG assets plus per-figure Tesseract OCR sidecars
  (no embedded base64 image blobs), with fallback placeholders only when image
  extraction is disabled or a crop is unavailable;
- post-processing cleanup that removes invisible LaTeXiT `<latexit ...>`
  metadata blobs (and the single-character-per-paragraph garbage they cause in
  some Keynote/LaTeXiT PDFs), strips invisible/control characters and
  normalizes non-breaking spaces while preserving normal text;
- Hugging Face offline environment variables so conversion does not access the
  network after model setup.

Persistent worker subprocesses load the models once and convert page-range
chunks in parallel. Each document is chunked (20 pages by default) into
`state/chunks/<attachmentkey>/` locally (or `jobs/<attachmentkey>/` remotely);
completed chunks (Markdown plus their figure/OCR asset manifest and files) are
kept across crashes, so a large initial run can be resumed without repeating
finished chunks. Figure assets from all chunks are assembled into
`data/zotero/assets/<citekey>/` when the document is finalized. The chunk cache
is removed after the final Markdown document and assets are written and
committed.

Local Docling runs on CPU and formula enrichment is slow; a full initial
indexing run of the ~150k-page library can take days. The remote GPU workflow is
described below. Differential later runs only process changed PDFs.

## Differential updates (local)

State is stored under `/mnt/d/val/note/shadowshelf/state`. For every PDF
attachment, the updater records source size/mtime, pipeline/options fingerprint,
metadata hash, page count and per-document chunk progress. On `update`:

- unchanged PDFs with matching source fingerprint and pipeline/options
  fingerprint are skipped;
- changed/new PDFs are converted and atomically written (Markdown and assets);
- interrupted conversions resume from existing chunk files only when both the
  Markdown and its referenced asset files are intact;
- metadata-only changes are re-composed from the existing generated Markdown
  body without rerunning Docling;
- removed Zotero attachments/output files/chunk caches and generated orphan
  `assets/<name>/` directories are cleaned up;
- `library.bib`, `index.tsv`, and `README.md` are regenerated if changed.

A lock prevents concurrent shadowshelf operations (exit code 3 if busy). Every
completed document is committed immediately, so a long initial run is
resumable and can be monitored with `shadowshelf status`.

## Remote GPU workflow

The remote server is configured in `~/.config/shadowshelf/config.yml` (default
host `filmcutter`, root `C:/Users/dm5635/shadowshelf`). One-time server setup
(Python/venv, GPU PyTorch, Docling, Tesseract + German language data, cached
HF models) is documented in [REMOTE_SETUP.md](REMOTE_SETUP.md). Nothing is
installed on the server automatically by shadowshelf; run those PowerShell
commands yourself. The host's SSH port is handled by `~/.ssh/config`, not by
`shadowshelf.yml`.

```sh
uv run shadowshelf push                 # upload PDFs needing conversion + queue/start worker
uv run shadowshelf status               # local and remote progress
uv run shadowshelf pull                 # fetch completed remote Markdown into data/zotero/
```

(When installed as a tool, use `shadowshelf ...` instead of `uv run
shadowshelf ...`.)

`push` compares local state to the Zotero library, uploads only PDFs that need
conversion, skips documents already queued/running/done on the server, writes
the PDF first and a manifest second, then ensures the configured number of
detached remote workers is running. `pull` fetches completed `out/<key>.md`
files and their `out/<key>.assets.zip` figure/OCR archive, rewrites frontmatter,
extracts the assets into `data/zotero/assets/<citekey>/`, updates
`index.tsv`/`library.bib`, commits state, and acknowledges/removes the remote
output. Remote jobs whose source fingerprint or pipeline version no longer
matches are discarded instead of pulled. Use `--only KEY`, `--limit N`,
`--force` (push), `--no-images`/`--no-image-ocr` when explicitly desired, and
`--verbose`/`--quiet` as needed.

`push -w`/`push --watch` runs the normal push and then immediately switches to
a live-refreshing `status --watch`. `status --watch` refreshes the normal
status view at the configured interval (`watch.interval`, default 15 seconds;
`--watch-interval` overrides per invocation) until Ctrl-C. `pull --watch` is
accepted and ignored. `--history` on `push` and `pull` shows the invocation log
(newest first); `--history=N` limits it to the N most recent actions. The log
is stored in `<state_dir>/action-history.jsonl`.

Single PDFs can be converted through the same remote worker pipeline without
going through the Zotero library:

```sh
shadowshelf single push paper.pdf other.pdf --output /tmp/out
shadowshelf single push 'drafts/*.pdf'        # defaults to *.pdf in cwd
shadowshelf single status --watch
shadowshelf single pull                       # next to each source PDF
shadowshelf single pull --force               # allow overwriting outputs
```

Single jobs are queued with a higher priority than Zotero jobs (defaults:
`single: 100`, `zotero: 10`), after any previously queued single jobs. A running
job only yields at its next chunk boundary, so enqueuing a single file never
interrupts or slows an in-flight chunk. Pull places `file.md` and
`assets/file/` next to the source PDF, or in the `--output` directory recorded
at push time; existing outputs are never silently overwritten without
`--force`. `single push`, `single status` and `single pull` all accept
`--watch`/`-w`, `--json` and `--history[=N]` (plus `--history` on the history
view).

Remote load is tuned in the configuration file:

```yaml
pipeline:
  formula_max_tokens: 512   # enforced cap for CodeFormulaV2 generation
remote:
  host: filmcutter    # port comes from ~/.ssh/config
  workers: 1          # concurrent detached worker processes (1 on 6 GB VRAM)
  threads: 8          # Docling CPU threads per worker (i7-10700 has 16 logical CPUs)
  batch_size: 2       # Docling batch size per worker (6 GB VRAM GPU)
  priority: below_normal   # normal | below_normal | idle (Windows priority class)
  priorities:
    zotero: 10        # higher number = runs first
    single: 100       # `single push` jobs preempt Zotero jobs at chunk boundaries
watch:
  interval: 15.0      # seconds between --watch refreshes
```

Workers claim jobs with per-key locks so multiple workers never duplicate
chunks. They lower their own Windows process priority (`below_normal` by
default; `idle` is even gentler) so the desktop, OS and SSH sessions preempt
conversion load. Each worker loads its own full Docling model set and peaks
around 3-5 GB VRAM in fp16 plus 13-14 GB system RAM on the GTX 1660 Ti. One
worker already keeps the GPU busy and overlaps CPU OCR/parsing stages with GPU
work; running two workers on a 6 GB card duplicates model/activation memory,
spills into shared memory and pressures host RAM, so only raise `workers` on a
larger GPU (12 GB+ VRAM) with ample host RAM. 8 GB VRAM gives a single worker
comfortable headroom; 6 GB works with the fp16 formula path below.

`shadowshelf status` shows live GPU memory/utilisation, worker chunk/page
progress, recent stage/formula timings, VRAM reserved/peak and queue backlog
throughput/ETA. It renders a colored/unicode human view on TTYs (override with
`SHADOWSHELF_COLOR=always|never` or `NO_COLOR`), machine-readable JSON with
`--json`, minimal grep-friendly output (or minimal JSON) with `--simple
[--json]`, remote-only output with `--remote`, and persisted per-chunk
performance history with `--performance`. Each worker logs a per-chunk summary
with stage totals, CodeFormulaV2 element/token throughput and VRAM usage; those
timings also feed the ETA estimate and are appended to
`logs/performance.jsonl` on the remote server.

Conversion history is kept permanently for diagnosing failures and planning
larger libraries:

- Local runs append lifecycle, per-chunk timings and errors to
  `<state_dir>/history.jsonl` (`update_start`, `chunk_done`, `document_done`,
  `document_error`, `update_done`, ...).
- Remote workers append durable lifecycle records to `logs/history.jsonl`
  (`worker_start`, `converter_loaded`, `job_start`, `job_done`, `job_error`, ...),
  alongside `logs/performance.jsonl` and the append-only `logs/worker.log`.
- Remote logs are never deleted by `ack`, `drop` or chunk cleanup. Each
  `shadowshelf pull` merges them into `<state_dir>/remote-logs/` locally, so the
  history survives remote cleanup, worker restarts and server loss. The files
  are JSONL (one JSON object per line) and can be inspected with `jq`, `rg` or
  `shadowshelf status --remote --performance`.

Metadata-only changes (frontmatter fields, citekey/output rename) recompose from
an existing generated Markdown body instead of rerunning Docling or re-uploading
the PDF; conversion runs again only when the source PDF, pipeline fingerprint,
output file or state requires it. Transient chunk caches are still removed after
assembly.

Runtime patches in the worker keep conversion throughput sane: CodeFormulaV2
generation is capped by `pipeline.formula_max_tokens` (upstream Docling
hardcodes 2048 tokens per formula unless clamped), on pre-Ampere CUDA GPUs
(such as the GTX 1660 Ti) the formula VLM runs in float16 instead of the
unsupported/slow bfloat16 path (measured ~1.4x faster and ~3x lower peak VRAM
with equivalent output), and formula elements are batched 10 at a time on CUDA
instead of 5. The Tesseract CLI OCR model also skips unnecessary
orientation/script-detection subprocesses when explicit languages (`eng+deu`)
are configured. On formula-heavy books, formula enrichment can dominate (>90%
of a dense page); lowering `formula_max_tokens` (for example to 256) or setting
`pipeline.formula: false` is the next biggest local lever if stage timings show
it dominates, and an OpenAI-compatible vision endpoint can be considered for
optional offload. When in doubt, inspect the per-chunk timings in
`shadowshelf status` and the remote worker log first.

## Commands

From the repository, prefix commands with `uv run`; if installed with `uv tool
install`, invoke `shadowshelf` directly.

Help output uses the same unicode/ANSI styling as status (controlled by
`SHADOWSHELF_COLOR`/`NO_COLOR`) and can be queried as JSON:

```sh
shadowshelf help                      # styled overview
shadowshelf help single push          # styled help for a subcommand
shadowshelf help --json               # machine-readable command tree and options
shadowshelf single push --help --json # machine-readable help for one command
```

```sh
shadowshelf update --quiet          # local differential refresh
shadowshelf update --only KEY       # refresh matching attachment/parent/citekey/file
shadowshelf update --limit 5        # limit new/changed PDFs (testing)
shadowshelf update --verbose        # per-document/chunk progress
shadowshelf update --jobs 2 --threads 4       # local Docling workers / threads
shadowshelf update --chunk-pages 20           # resumable chunk size
shadowshelf push                    # upload needed PDFs to remote GPU server
shadowshelf pull                    # fetch completed remote conversions
shadowshelf status                  # local + remote counts, pages, errors, progress
shadowshelf status --simple         # grep-friendly minimal status
shadowshelf status --simple --json  # minimal machine-readable JSON
shadowshelf status --json           # full machine-readable status JSON
shadowshelf status --remote --performance  # remote only + chunk performance history
shadowshelf status --watch          # live-refreshing status
shadowshelf push --watch            # push, then live-refreshing status
shadowshelf push --history=10       # recent push/pull invocations
shadowshelf pull --history          # same action history
shadowshelf single push paper.pdf --output out/  # convert specific PDFs
shadowshelf single status --json --watch         # machine-readable live progress
shadowshelf single pull --force                  # fetch, overwrite if needed
shadowshelf doctor                  # check paths and local tools/models
```

Other environment overrides: `SHADOWSHELF_ROOT`, `SHADOWSHELF_ZOTERO_DIR`,
`SHADOWSHELF_OUTPUT_DIR`/`SHADOWSHELF_DATA_DIR`, `SHADOWSHELF_STATE_DIR`,
`SHADOWSHELF_CONFIG`, `SHADOWSHELF_JOBS`, `SHADOWSHELF_THREADS`,
`SHADOWSHELF_CHUNK_PAGES`, `SHADOWSHELF_FORMULA_MAX_TOKENS`,
`SHADOWSHELF_OCR_LANG`, `SHADOWSHELF_TESSERACT_CMD`,
`SHADOWSHELF_TESSDATA_PREFIX`, plus `SHADOWSHELF_REMOTE_*` for remote host/root/
python/device/workers/priority/threads/batch/timeouts.

## Tests

```sh
cd /mnt/d/val/note/shadowshelf-git/shadowshelf
uv run python -m unittest discover -s tests -v
```

The tests use synthetic fixtures and local helper tests; they never modify the
real Zotero mirror or contact external servers.
