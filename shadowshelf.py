#!/usr/bin/env python3
"""shadowshelf: differential Markdown mirror of local document libraries.

The Zotero data directory is only read (via a temporary SQLite snapshot).
Searchable files live in <root>/data/zotero; small state metadata and
transient per-document chunk caches live in <root>/state.
PDF conversion can run locally with Docling or on the configured remote GPU
server (push/pull); both use the same local-model Docling standard pipeline.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import fcntl
import fnmatch
import hashlib
import json
import os
import queue
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import unicodedata
import zipfile
from pathlib import Path

from shadowshelf_docling_worker import PIPELINE_VERSION, clean_docling_markdown, format_duration

DEFAULT_ROOT_DIR = Path(
    os.environ.get("SHADOWSHELF_ROOT", "/mnt/d/val/note/shadowshelf")
)
DEFAULT_ZOTERO_DIR = Path(
    os.environ.get("SHADOWSHELF_ZOTERO_DIR", "/mnt/d/val/note/zotero")
)
DEFAULT_OUTPUT_DIR = Path(
    os.environ.get(
        "SHADOWSHELF_OUTPUT_DIR",
        os.environ.get("SHADOWSHELF_DATA_DIR", str(DEFAULT_ROOT_DIR / "data")),
    )
)
DEFAULT_STATE_DIR = Path(
    os.environ.get("SHADOWSHELF_STATE_DIR", str(DEFAULT_ROOT_DIR / "state"))
).expanduser()
def _default_config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    config_root = Path(base).expanduser() if base else Path.home() / ".config"
    return config_root / "shadowshelf" / "config.yml"


DEFAULT_CONFIG_PATH = _default_config_path()
OUTPUT_SUBDIR = "zotero"

STATE_SCHEMA_VERSION = "2"
GENERATOR = "shadowshelf"
ENGINE_NAME = "docling-standard"


# ---------------------------------------------------------------------------
# YAML configuration


def _default_config() -> dict:
    return {
        "paths": {
            "zotero_dir": str(DEFAULT_ZOTERO_DIR),
            "root_dir": str(DEFAULT_ROOT_DIR),
            "data_dir": str(DEFAULT_OUTPUT_DIR),
            "state_dir": str(DEFAULT_STATE_DIR),
            "output_subdir": OUTPUT_SUBDIR,
        },
        "pipeline": {
            "ocr": True,
            "ocr_lang": "eng+deu",
            "formula": True,
            "formula_max_tokens": 512,
            "chunk_pages": 20,
            "image_assets": True,
            "image_ocr": True,
            "tesseract_cmd": "",
            "tessdata_prefix": "",
        },
        "local": {"jobs": 2, "threads": 4},
        "watch": {"interval": 15.0},
        "remote": {
            "host": "filmcutter",
            "root": "C:/Users/dm5635/shadowshelf",
            "python": "C:/Users/dm5635/shadowshelf/.venv/Scripts/python.exe",
            "script": "shadowshelf_remote.py",
            "device": "cuda",
            "workers": 1,
            "priority": "below_normal",
            "threads": 8,
            "batch_size": 2,
            "chunk_pages": 20,
            "tesseract_cmd": "",
            "tessdata_prefix": "",
            "connect_timeout": 20,
            "command_timeout": 120,
            # Job queue priorities: higher numbers run first. All single-file
            # jobs run before regular Zotero jobs; equal priorities stay FIFO.
            "priorities": {"zotero": 10, "single": 100},
        },
    }


def _merge_config(base: dict, loaded: dict) -> dict:
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for section, values in (loaded or {}).items():
        if isinstance(values, dict) and isinstance(out.get(section), dict):
            out[section].update(values)
        else:
            out[section] = values
    return out


def _load_config(path: str | None = None) -> tuple[Path | None, dict]:
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path).expanduser())
    elif os.environ.get("SHADOWSHELF_CONFIG"):
        candidates.append(Path(os.environ["SHADOWSHELF_CONFIG"]).expanduser())
    else:
        candidates.append(DEFAULT_CONFIG_PATH)
    chosen = None
    for cand in candidates:
        if cand.exists():
            chosen = cand
            break
    cfg = _default_config()
    if chosen is None:
        if path:
            raise SystemExit(f"config file not found: {path}")
        return None, cfg
    try:
        import yaml

        loaded = yaml.safe_load(chosen.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        raise SystemExit(f"failed to read config {chosen}: {exc}")
    if not isinstance(loaded, dict):
        raise SystemExit(f"config root must be a mapping: {chosen}")
    return chosen, _merge_config(cfg, loaded)


def _choose(cli_value, env_name: str, cfg_value, default):
    if cli_value is not None:
        return cli_value
    env_val = os.environ.get(env_name)
    if env_val is not None and env_val != "":
        return env_val
    if cfg_value is not None and cfg_value != "":
        return cfg_value
    return default


def _resolve_runtime(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve YAML config + environment + CLI overrides into args."""
    cfg_path, cfg = _load_config(getattr(args, "config", None))
    paths = cfg.get("paths") or {}
    pipeline = cfg.get("pipeline") or {}
    local = cfg.get("local") or {}
    remote = cfg.get("remote") or {}
    watch_cfg = cfg.get("watch") or {}
    args.config_path = str(cfg_path) if cfg_path else None
    args.cfg = cfg
    root_dir = Path(
        _choose(None, "SHADOWSHELF_ROOT", paths.get("root_dir"), str(DEFAULT_ROOT_DIR))
    ).expanduser()
    args.zotero_dir = str(
        Path(
            _choose(
                getattr(args, "zotero_dir", None),
                "SHADOWSHELF_ZOTERO_DIR",
                paths.get("zotero_dir"),
                str(DEFAULT_ZOTERO_DIR),
            )
        ).expanduser()
    )
    args.output_dir = str(
        Path(
            _choose(
                getattr(args, "output_dir", None),
                "SHADOWSHELF_OUTPUT_DIR",
                paths.get("data_dir"),
                str(root_dir / "data"),
            )
        ).expanduser()
    )
    args.state_dir = str(
        Path(
            _choose(
                getattr(args, "state_dir", None),
                "SHADOWSHELF_STATE_DIR",
                paths.get("state_dir"),
                str(root_dir / "state"),
            )
        ).expanduser()
    )
    args.output_subdir = str(paths.get("output_subdir") or OUTPUT_SUBDIR)
    if getattr(args, "no_ocr", None) is None:
        args.no_ocr = not bool(pipeline.get("ocr", True))
    elif args.no_ocr:
        args.no_ocr = True
    if getattr(args, "no_formula", None) is None:
        args.no_formula = not bool(pipeline.get("formula", True))
    elif args.no_formula:
        args.no_formula = True
    if getattr(args, "no_images", None) is None:
        args.no_images = not bool(pipeline.get("image_assets", True))
    elif args.no_images:
        args.no_images = True
    if getattr(args, "no_image_ocr", None) is None:
        args.no_image_ocr = not bool(pipeline.get("image_ocr", True))
    elif args.no_image_ocr:
        args.no_image_ocr = True
    args.tesseract_cmd = str(
        _choose(
            None,
            "SHADOWSHELF_TESSERACT_CMD",
            pipeline.get("tesseract_cmd"),
            "",
        )
        or ""
    )
    args.tessdata_prefix = str(
        _choose(
            None,
            "SHADOWSHELF_TESSDATA_PREFIX",
            pipeline.get("tessdata_prefix"),
            "",
        )
        or ""
    )
    args.ocr_lang = str(
        _choose(
            getattr(args, "ocr_lang", None),
            "SHADOWSHELF_OCR_LANG",
            pipeline.get("ocr_lang"),
            "eng+deu",
        )
    )
    args.formula_max_tokens = int(
        _choose(
            getattr(args, "formula_max_tokens", None),
            "SHADOWSHELF_FORMULA_MAX_TOKENS",
            pipeline.get("formula_max_tokens"),
            512,
        )
    )
    args.chunk_pages = int(
        _choose(
            getattr(args, "chunk_pages", None),
            "SHADOWSHELF_CHUNK_PAGES",
            pipeline.get("chunk_pages"),
            20,
        )
    )
    args.jobs = int(
        _choose(
            getattr(args, "jobs", None),
            "SHADOWSHELF_JOBS",
            local.get("jobs"),
            2,
        )
    )
    args.threads = int(
        _choose(
            getattr(args, "threads", None),
            "SHADOWSHELF_THREADS",
            local.get("threads"),
            4,
        )
    )
    args.remote = dict(remote)
    args.remote_host = str(
        _choose(None, "SHADOWSHELF_REMOTE_HOST", remote.get("host"), "filmcutter")
    )
    args.remote_root = str(
        _choose(
            None,
            "SHADOWSHELF_REMOTE_ROOT",
            remote.get("root"),
            "C:/Users/dm5635/shadowshelf",
        )
    )
    args.remote_python = str(
        _choose(
            None,
            "SHADOWSHELF_REMOTE_PYTHON",
            remote.get("python"),
            f"{args.remote_root}/.venv/Scripts/python.exe",
        )
    )
    args.remote_script = str(remote.get("script") or "shadowshelf_remote.py")
    args.remote_device = str(
        _choose(None, "SHADOWSHELF_REMOTE_DEVICE", remote.get("device"), "cuda")
    )
    args.remote_workers = int(
        _choose(None, "SHADOWSHELF_REMOTE_WORKERS", remote.get("workers"), 1)
    )
    args.remote_priority = str(
        _choose(
            None,
            "SHADOWSHELF_REMOTE_PRIORITY",
            remote.get("priority"),
            "below_normal",
        )
    )
    args.remote_threads = int(
        _choose(None, "SHADOWSHELF_REMOTE_THREADS", remote.get("threads"), 8)
    )
    args.remote_batch_size = int(
        _choose(None, "SHADOWSHELF_REMOTE_BATCH_SIZE", remote.get("batch_size"), 2)
    )
    args.remote_chunk_pages = int(
        _choose(
            None,
            "SHADOWSHELF_REMOTE_CHUNK_PAGES",
            remote.get("chunk_pages"),
            args.chunk_pages,
        )
    )
    args.remote_tesseract_cmd = str(
        _choose(
            None,
            "SHADOWSHELF_REMOTE_TESSERACT_CMD",
            remote.get("tesseract_cmd"),
            "",
        )
    )
    args.remote_tessdata_prefix = str(
        _choose(
            None,
            "SHADOWSHELF_REMOTE_TESSDATA_PREFIX",
            remote.get("tessdata_prefix"),
            "",
        )
    )
    args.remote_connect_timeout = int(
        _choose(
            None,
            "SHADOWSHELF_REMOTE_CONNECT_TIMEOUT",
            remote.get("connect_timeout"),
            20,
        )
    )
    args.remote_command_timeout = int(
        _choose(
            None,
            "SHADOWSHELF_REMOTE_COMMAND_TIMEOUT",
            remote.get("command_timeout"),
            120,
        )
    )
    priorities = remote.get("priorities")
    if not isinstance(priorities, dict):
        priorities = cfg.get("priorities")
    if not isinstance(priorities, dict):
        priorities = {}
    args.remote_zotero_priority = int(
        _choose(
            getattr(args, "remote_zotero_priority", None),
            "SHADOWSHELF_REMOTE_ZOTERO_PRIORITY",
            priorities.get("zotero", remote.get("zotero_priority")),
            10,
        )
    )
    args.remote_single_priority = int(
        _choose(
            getattr(args, "remote_single_priority", None),
            "SHADOWSHELF_REMOTE_SINGLE_PRIORITY",
            priorities.get(
                "single",
                priorities.get(
                    "single_file",
                    remote.get("single_priority"),
                ),
            ),
            100,
        )
    )
    args.watch_interval = float(
        _choose(
            getattr(args, "watch_interval", None),
            "SHADOWSHELF_WATCH_INTERVAL",
            watch_cfg.get("interval"),
            15.0,
        )
    )
    if args.watch_interval < 0:
        args.watch_interval = 0.0
    return args


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _log(msg: str, *, quiet: bool = False) -> None:
    if quiet:
        return
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _append_local_history(state_dir: Path, event: str, **fields) -> None:
    """Append durable local conversion history to state_dir/history.jsonl.

    This is never rotated or removed by cleanup/ack/update and captures local
    timings/failures for future reference.
    """
    record = {
        "schema": "shadowshelf-history-v1",
        "timestamp": _now_iso(),
        "event": str(event),
        **fields,
    }
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        path = state_dir / "history.jsonl"
        line = (
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
    except Exception:
        pass


def _action_history_path(state_dir: Path) -> Path:
    return state_dir / "action-history.jsonl"


def _record_action_history(
    state_dir: Path,
    action: str,
    summary: dict,
    *,
    status: str = "ok",
    details: dict | None = None,
) -> None:
    """Append one push/pull invocation record to the durable action log."""
    record = {
        "schema": "shadowshelf-actions-v1",
        "timestamp": _now_iso(),
        "action": str(action),
        "status": str(status),
        "summary": dict(summary or {}),
    }
    if details:
        record["details"] = details
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        line = (
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        with open(_action_history_path(state_dir), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
    except Exception:
        # History must never break the actual push/pull operation.
        pass


def _read_action_history(state_dir: Path, limit: int | None = None) -> list[dict]:
    path = _action_history_path(state_dir)
    records: list[dict] = []
    if not path.exists():
        return records
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict) and obj.get("action"):
                    records.append(obj)
    except OSError:
        return []
    records.reverse()  # most recent first
    if limit is not None:
        records = records[: max(0, int(limit))]
    return records


def _render_action_history(
    state_dir: Path,
    *,
    as_json: bool = False,
    limit: int | None = 20,
) -> None:
    records = _read_action_history(state_dir)
    total = len(records)
    if limit is not None:
        records = records[: max(0, int(limit))]
    if as_json:
        print(json.dumps(records, ensure_ascii=False, indent=2, sort_keys=True))
        return
    color = _status_use_color()

    def c(text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if color else text

    def bold(text: str) -> str:
        return c(text, "1")

    def dim(text: str) -> str:
        return c(text, "90")

    def green(text: str) -> str:
        return c(text, "32")

    def red(text: str) -> str:
        return c(text, "31")

    def cyan(text: str) -> str:
        return c(text, "36")

    print(
        bold(cyan("shadowshelf action history"))
        + "  "
        + dim(f"{len(records)} shown / {total} recorded")
    )
    if not records:
        print("  " + dim("○ no push/pull actions recorded yet"))
        return
    for rec in records:
        ts = str(rec.get("timestamp") or "")
        if len(ts) >= 19:
            ts = ts[:19].replace("T", " ")
        ok = str(rec.get("status") or "ok") == "ok"
        mark = green("✓") if ok else red("✗")
        action = str(rec.get("action") or "?")
        summary = rec.get("summary") or {}
        if isinstance(summary, dict):
            summary_text = "  ".join(
                f"{k}={summary[k]}"
                for k in sorted(summary)
            )
        else:
            summary_text = str(summary)
        details = rec.get("details") or {}
        extra = ""
        if isinstance(details, dict):
            if details.get("output_dir"):
                extra = f"  {dim('output=' + str(details.get('output_dir')))}"
            elif details.get("cwd") and action.startswith("single"):
                extra = f"  {dim('cwd=' + str(details.get('cwd')))}"
        print(
            f"  {dim(ts)}  {mark} {bold(action.ljust(12))}  {summary_text}{extra}"
        )


# ---------------------------------------------------------------------------
# State database


def _state_connect(state_dir: Path) -> sqlite3.Connection:
    state_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(state_dir / "state.sqlite"), timeout=30)
    con.row_factory = sqlite3.Row
    # DELETE journal mode is friendlier to Windows-backed drvfs mounts than WAL.
    try:
        con.execute("PRAGMA journal_mode=DELETE")
        con.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.DatabaseError:
        pass
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS docs (
            attachment_key TEXT PRIMARY KEY,
            parent_key TEXT,
            item_key TEXT,
            source_path TEXT,
            source_size INTEGER,
            source_mtime_ns INTEGER,
            engine_version TEXT,
            status TEXT,
            error TEXT,
            output_rel TEXT,
            metadata_hash TEXT,
            page_count INTEGER,
            ocr TEXT,
            duration REAL,
            chunks_done INTEGER DEFAULT 0,
            chunks_total INTEGER DEFAULT 0,
            updated_at TEXT
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        )
        """
    )
    con.execute(
        "INSERT OR IGNORE INTO meta(key,value) VALUES('schema_version',?)",
        (STATE_SCHEMA_VERSION,),
    )
    con.execute(
        "INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version',?)",
        (STATE_SCHEMA_VERSION,),
    )
    con.commit()
    return con


def _state_docs(con: sqlite3.Connection) -> dict[str, dict]:
    rows = con.execute("SELECT * FROM docs").fetchall()
    return {row["attachment_key"]: dict(row) for row in rows}


def _state_upsert(con: sqlite3.Connection, row: dict) -> None:
    con.execute(
        """
        INSERT INTO docs (
            attachment_key, parent_key, item_key, source_path, source_size,
            source_mtime_ns, engine_version, status, error, output_rel,
            metadata_hash, page_count, ocr, duration, chunks_done, chunks_total,
            updated_at
        ) VALUES (
            :attachment_key, :parent_key, :item_key, :source_path, :source_size,
            :source_mtime_ns, :engine_version, :status, :error, :output_rel,
            :metadata_hash, :page_count, :ocr, :duration, :chunks_done,
            :chunks_total, :updated_at
        )
        ON CONFLICT(attachment_key) DO UPDATE SET
            parent_key=excluded.parent_key,
            item_key=excluded.item_key,
            source_path=excluded.source_path,
            source_size=excluded.source_size,
            source_mtime_ns=excluded.source_mtime_ns,
            engine_version=excluded.engine_version,
            status=excluded.status,
            error=excluded.error,
            output_rel=excluded.output_rel,
            metadata_hash=excluded.metadata_hash,
            page_count=excluded.page_count,
            ocr=excluded.ocr,
            duration=excluded.duration,
            chunks_done=excluded.chunks_done,
            chunks_total=excluded.chunks_total,
            updated_at=excluded.updated_at
        """,
        row,
    )


# ---------------------------------------------------------------------------
# Zotero snapshot and metadata loading


def _snapshot_zotero_db(
    zotero_dir: Path, tmp_parent: Path | None = None
) -> tuple[Path, sqlite3.Connection]:
    src = zotero_dir / "zotero.sqlite"
    if not src.exists():
        raise FileNotFoundError(f"Zotero database not found: {src}")
    last_error: Exception | None = None
    for attempt in range(3):
        if tmp_parent is not None:
            tmp_parent.mkdir(parents=True, exist_ok=True)
        tmpdir = Path(
            tempfile.mkdtemp(prefix="db-snapshot-", dir=str(tmp_parent) if tmp_parent else None)
        )
        try:
            shutil.copy2(src, tmpdir / "zotero.sqlite")
            for suffix in ("-wal", "-shm"):
                extra = zotero_dir / f"zotero.sqlite{suffix}"
                if extra.exists():
                    shutil.copy2(extra, tmpdir / f"zotero.sqlite{suffix}")
            con = sqlite3.connect(str(tmpdir / "zotero.sqlite"), timeout=30)
            check = con.execute("PRAGMA quick_check").fetchone()
            if not check or str(check[0]).lower() != "ok":
                con.close()
                raise RuntimeError(f"database snapshot quick_check failed: {check}")
            return tmpdir, con
        except Exception as exc:  # retry on a torn copy while Zotero is writing
            last_error = exc
            shutil.rmtree(tmpdir, ignore_errors=True)
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"could not snapshot Zotero database: {last_error}")


def _table_has_column(con: sqlite3.Connection, table: str, column: str) -> bool:
    return any(r[1] == column for r in con.execute(f"PRAGMA table_info({table})"))


def _normalize_creator_name(c: dict) -> str:
    first = (c.get("first") or "").strip()
    last = (c.get("last") or "").strip()
    if first and last:
        return f"{last}, {first}"
    return last or first


def _load_library(
    con: sqlite3.Connection, zotero_dir: Path, output_subdir: str = OUTPUT_SUBDIR
) -> tuple[dict[int, dict], list[dict], list[str]]:
    deleted_sql = "SELECT itemID FROM deletedItems"
    warnings: list[str] = []
    records: dict[int, dict] = {}

    item_rows = con.execute(
        f"""
        SELECT i.itemID, i.key, t.typeName
        FROM items i
        JOIN itemTypesCombined t ON t.itemTypeID = i.itemTypeID
        WHERE i.itemID NOT IN ({deleted_sql})
          AND t.typeName NOT IN ('attachment', 'note', 'annotation')
        """
    ).fetchall()
    for item_id, key, type_name in item_rows:
        records[int(item_id)] = {
            "item_id": int(item_id),
            "key": key,
            "type": type_name,
            "fields": {},
            "creators": [],
            "tags": [],
            "collections": [],
            "is_pseudo": False,
        }

    fields_by_item: dict[int, dict[str, str]] = {}
    for item_id, field_name, value in con.execute(
        f"""
        SELECT d.itemID, f.fieldName, v.value
        FROM itemData d
        JOIN fieldsCombined f ON f.fieldID = d.fieldID
        JOIN itemDataValues v ON v.valueID = d.valueID
        WHERE d.itemID NOT IN ({deleted_sql})
        """
    ):
        fields_by_item.setdefault(int(item_id), {})[field_name] = value

    creators_by_item: dict[int, list[dict]] = {}
    for item_id, first, last, field_mode, creator_type in con.execute(
        f"""
        SELECT ic.itemID, c.firstName, c.lastName, c.fieldMode,
               COALESCE(ct.creatorType, '')
        FROM itemCreators ic
        JOIN creators c ON c.creatorID = ic.creatorID
        LEFT JOIN creatorTypes ct ON ct.creatorTypeID = ic.creatorTypeID
        WHERE ic.itemID NOT IN ({deleted_sql})
        ORDER BY ic.itemID, ic.orderIndex
        """
    ):
        creators_by_item.setdefault(int(item_id), []).append(
            {
                "first": first or "",
                "last": last or "",
                "mode": int(field_mode or 0),
                "type": (creator_type or "").lower(),
            }
        )

    tags_by_item: dict[int, list[str]] = {}
    for item_id, name in con.execute(
        f"""
        SELECT it.itemID, t.name
        FROM itemTags it
        JOIN tags t ON t.tagID = it.tagID
        WHERE it.itemID NOT IN ({deleted_sql})
        """
    ):
        value = (name or "").strip()
        if value:
            tags_by_item.setdefault(int(item_id), []).append(value)

    collections_by_item: dict[int, list[str]] = {}
    try:
        for item_id, name in con.execute(
            f"""
            SELECT ci.itemID, c.collectionName
            FROM collectionItems ci
            JOIN collections c ON c.collectionID = ci.collectionID
            WHERE ci.itemID NOT IN ({deleted_sql})
            """
        ):
            value = (name or "").strip()
            if value:
                collections_by_item.setdefault(int(item_id), []).append(value)
    except sqlite3.Error:
        # Older/newer schema variants: collections are optional metadata.
        pass

    for item_id, rec in records.items():
        rec["fields"] = fields_by_item.get(item_id, {})
        rec["creators"] = creators_by_item.get(item_id, [])
        rec["tags"] = sorted(set(tags_by_item.get(item_id, [])))
        rec["collections"] = sorted(set(collections_by_item.get(item_id, [])))

    att_rows = con.execute(
        f"""
        SELECT i.itemID, i.key, a.parentItemID, a.contentType, a.path, a.linkMode
        FROM itemAttachments a
        JOIN items i ON i.itemID = a.itemID
        WHERE i.itemID NOT IN ({deleted_sql})
          AND (
              a.contentType = 'application/pdf'
              OR lower(COALESCE(a.path, '')) LIKE '%.pdf'
          )
        ORDER BY i.itemID
        """
    ).fetchall()

    attachments: list[dict] = []
    for att_item_id, att_key, parent_id, content_type, path, link_mode in att_rows:
        if path and not str(path).lower().startswith("storage:"):
            raw = Path(str(path))
            src = raw if raw.is_absolute() else zotero_dir / raw
        elif path:
            src = zotero_dir / "storage" / att_key / str(path)[len("storage:") :]
        else:
            src = None
        parent_id = int(parent_id) if parent_id is not None else None
        if parent_id is not None and parent_id in records:
            rec = records[parent_id]
            rec_id = parent_id
        else:
            # Standalone PDF attachments (or orphaned attachments) become
            # pseudo records so they still get metadata and a BibTeX entry.
            rec_id = int(att_item_id)
            if rec_id not in records:
                rec = {
                    "item_id": rec_id,
                    "key": att_key,
                    "type": "document",
                    "fields": fields_by_item.get(rec_id, {}),
                    "creators": creators_by_item.get(rec_id, []),
                    "tags": sorted(set(tags_by_item.get(rec_id, []))),
                    "collections": sorted(set(collections_by_item.get(rec_id, []))),
                    "is_pseudo": True,
                }
                records[rec_id] = rec
            else:
                rec = records[rec_id]
        if src is None:
            warnings.append(f"PDF attachment has no path: {att_key}")
        elif not src.exists():
            warnings.append(f"PDF file missing: {att_key} -> {src}")
        try:
            source_rel = src.relative_to(zotero_dir).as_posix() if src else ""
        except ValueError:
            source_rel = str(src) if src else ""
        attachments.append(
            {
                "attachment_key": att_key,
                "item_id": int(att_item_id),
                "parent_item_id": parent_id,
                "record_item_id": rec_id,
                "record": rec,
                "content_type": content_type,
                "path": path,
                "link_mode": link_mode,
                "source_path": str(src) if src else None,
                "source_rel": source_rel,
            }
        )

    _assign_citekeys(records)
    _assign_output_paths(attachments, output_subdir)
    return records, attachments, warnings


def _assign_citekeys(records: dict[int, dict]) -> None:
    used: set[str] = set()
    for rec in sorted(records.values(), key=lambda r: (r["item_id"], r["key"])):
        raw = str(rec["fields"].get("citationKey") or "").strip()
        if not raw:
            raw = f"zotero-{rec['key'].lower()}"
        raw = re.sub(r"[\s,{}()=]+", "_", raw).strip("._") or f"zotero-{rec['key'].lower()}"
        candidate = raw
        suffix = 2
        while candidate.casefold() in used:
            alt = f"{raw}-{rec['key'].lower()}"
            if alt.casefold() not in used:
                candidate = alt
            else:
                candidate = f"{raw}-{suffix}"
                suffix += 1
        used.add(candidate.casefold())
        rec["citekey"] = candidate


_INVALID_FS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _sanitize_filename(name: str, fallback: str = "document") -> str:
    text = unicodedata.normalize("NFKC", str(name)).strip()
    text = _INVALID_FS_RE.sub("_", text)
    text = re.sub(r"\s+", "_", text)
    text = text.strip(" .")
    if len(text) > 180:
        text = text[:180].rstrip(" .")
    return text or fallback


def _assign_output_paths(
    attachments: list[dict], output_subdir: str = OUTPUT_SUBDIR
) -> None:
    used: set[str] = set()
    for att in sorted(
        attachments, key=lambda a: (a["record_item_id"], a["item_id"], a["attachment_key"])
    ):
        base = _sanitize_filename(att["record"]["citekey"], fallback=att["attachment_key"])
        candidate = base
        if candidate.casefold() in used:
            candidate = _sanitize_filename(
                f"{base}-{att['attachment_key']}", fallback=att["attachment_key"]
            )
        suffix = 2
        while candidate.casefold() in used:
            candidate = _sanitize_filename(
                f"{base}-{att['attachment_key']}-{suffix}",
                fallback=att["attachment_key"],
            )
            suffix += 1
        used.add(candidate.casefold())
        att["file_key"] = candidate
        att["output_rel"] = f"{output_subdir}/{candidate}.md"


# ---------------------------------------------------------------------------
# Metadata, frontmatter, BibTeX


def _extract_year(fields: dict[str, str]) -> str:
    date = str(fields.get("date") or fields.get("year") or "")
    m = re.search(r"\b(1[5-9]\d{2}|20\d{2})\b", date)
    return m.group(1) if m else ""


def _first_field(fields: dict[str, str], *names: str) -> str:
    for name in names:
        value = fields.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _metadata_for_attachment(att: dict, zotero_dir: Path) -> dict:
    rec = att["record"]
    fields = rec["fields"]
    creators = rec["creators"]
    authors = [
        _normalize_creator_name(c)
        for c in creators
        if c.get("type") in ("", "author")
    ]
    if not authors and creators:
        authors = [_normalize_creator_name(c) for c in creators]
    editors = [
        _normalize_creator_name(c) for c in creators if c.get("type") == "editor"
    ]
    contributors = [
        _normalize_creator_name(c)
        for c in creators
        if c.get("type") not in ("", "author", "editor")
    ]
    title = _first_field(fields, "title")
    if not title:
        if att.get("source_path"):
            title = Path(att["source_path"]).stem
        else:
            title = rec["key"]
    publication = _first_field(
        fields,
        "publicationTitle",
        "proceedingsTitle",
        "bookTitle",
        "publisher",
        "university",
        "institution",
        "websiteTitle",
        "blogTitle",
        "newspaperTitle",
        "magazineTitle",
    )
    meta: dict = {
        "citekey": rec["citekey"],
        "zotero_key": rec["key"],
        "attachment_key": att["attachment_key"],
        "title": title,
        "authors": [a for a in authors if a],
        "editors": [e for e in editors if e],
        "year": _extract_year(fields),
        "date": _first_field(fields, "date"),
        "item_type": rec["type"],
        "publication": publication,
        "volume": _first_field(fields, "volume"),
        "issue": _first_field(fields, "issue", "number"),
        "pages": _first_field(fields, "pages"),
        "publisher": _first_field(fields, "publisher"),
        "place": _first_field(fields, "place"),
        "edition": _first_field(fields, "edition"),
        "series": _first_field(fields, "series"),
        "doi": _first_field(fields, "DOI"),
        "url": _first_field(fields, "url"),
        "isbn": _first_field(fields, "ISBN"),
        "issn": _first_field(fields, "ISSN"),
        "language": _first_field(fields, "language"),
        "abstract": _first_field(fields, "abstractNote"),
        "tags": list(rec["tags"]),
        "collections": list(rec["collections"]),
        "source_pdf": att.get("source_rel") or "",
    }
    if contributors:
        meta["contributors"] = [c for c in contributors if c]
    return meta


def _metadata_hash(meta: dict) -> str:
    payload = json.dumps(meta, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_FRONTMATTER_ORDER = [
    "title",
    "citekey",
    "zotero_key",
    "attachment_key",
    "item_type",
    "authors",
    "editors",
    "contributors",
    "year",
    "date",
    "publication",
    "volume",
    "issue",
    "pages",
    "publisher",
    "place",
    "edition",
    "series",
    "doi",
    "url",
    "isbn",
    "issn",
    "language",
    "abstract",
    "tags",
    "collections",
    "source_pdf",
    "md_engine",
    "md_engine_version",
    "generator",
]


def _yaml_value(value: object) -> list[str]:
    if isinstance(value, list):
        if not value:
            return ["[]"]
        lines = [""]
        for item in value:
            lines.append(f"  - {json.dumps(str(item), ensure_ascii=False)}")
        return lines
    if value is None:
        return ['""']
    return [json.dumps(str(value), ensure_ascii=False)]


def _compose_markdown(meta: dict, body: str, engine_version: str) -> str:
    fm = dict(meta)
    fm["md_engine"] = ENGINE_NAME
    fm["md_engine_version"] = engine_version
    fm["generator"] = GENERATOR
    keys = [k for k in _FRONTMATTER_ORDER if k in fm]
    keys.extend(sorted(k for k in fm if k not in keys))
    lines = ["---"]
    for key in keys:
        val = fm[key]
        rendered = _yaml_value(val)
        if len(rendered) == 1:
            lines.append(f"{key}: {rendered[0]}")
        else:
            lines.append(f"{key}:")
            lines.extend(rendered[1:])
    lines.append("---")
    body = clean_docling_markdown(body).strip()
    return "\n".join(lines) + "\n\n" + body + "\n"


def _markdown_body(text: str) -> str:
    """Strip the YAML frontmatter from a generated Markdown document."""
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            body = text[end + len("\n---\n") :]
            return body.lstrip("\n")
    return text


def _reusable_output_path(
    output_dir: Path, old: dict | None, output_path: Path
) -> Path | None:
    """Return an existing generated Markdown file reusable for a document.

    Metadata changes can change the citekey/output_rel; the converted body still
    lives at the previous output path and can be recomposed without re-running
    Docling. Only the old generated path and the current expected path are
    considered.
    """
    candidates: list[Path] = []
    if old and old.get("output_rel"):
        candidates.append(output_dir / str(old["output_rel"]))
    if output_path not in candidates:
        candidates.append(output_path)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def _engine_fingerprint(args: argparse.Namespace) -> str:
    if getattr(args, "no_images", False):
        image_mode = "placeholder"
    elif getattr(args, "no_image_ocr", False):
        image_mode = "assets"
    else:
        image_mode = "assets+ocr"
    return (
        f"{PIPELINE_VERSION}"
        f"|ocr={'0' if args.no_ocr else '1'}"
        f"|ocr_lang={args.ocr_lang}"
        f"|formula={'0' if args.no_formula else '1'}"
        f"|formula_max_tokens={args.formula_max_tokens}"
        f"|chunk_pages={args.chunk_pages}"
        f"|table=accurate|headings=1|images={image_mode}|pagebreaks=1"
    )


_BIB_TYPES = {
    "journalArticle": "article",
    "magazineArticle": "article",
    "newspaperArticle": "article",
    "article": "article",
    "book": "book",
    "bookSection": "incollection",
    "incollection": "incollection",
    "conferencePaper": "inproceedings",
    "thesis": "phdthesis",
    "report": "techreport",
    "manuscript": "unpublished",
    "preprint": "misc",
    "document": "misc",
    "presentation": "misc",
    "dataset": "misc",
    "attachment": "misc",
}


def _bib_entry_type(rec: dict) -> str:
    type_name = rec["type"]
    if type_name == "thesis":
        thesis_type = str(rec["fields"].get("thesisType") or "").lower()
        if "master" in thesis_type or "bachelor" in thesis_type:
            return "mastersthesis"
        return "phdthesis"
    return _BIB_TYPES.get(type_name, "misc")


def _bib_escape(value: object, *, url: bool = False) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text:
        return ""
    if url:
        return text
    text = text.replace("{", r"\{").replace("}", r"\}")
    text = text.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
    return text


def _bib_creators(creators: list[dict], role: str) -> str:
    names: list[str] = []
    for c in creators:
        if (c.get("type") or "") != role:
            continue
        first = (c.get("first") or "").strip()
        last = (c.get("last") or "").strip()
        if first and last:
            names.append(f"{last}, {first}")
        elif last or first:
            name = last or first
            if " and " in name.lower() or "{" in name:
                name = "{" + name + "}"
            names.append(name)
    return " and ".join(names)


def _bib_entry_for_record(rec: dict, markdown_rel: str | None) -> str:
    f = rec["fields"]
    entry_type = _bib_entry_type(rec)
    fields: list[tuple[str, str, bool]] = []

    def add(name: str, value: object, *, url: bool = False) -> None:
        s = _bib_escape(value, url=url)
        if s:
            fields.append((name, s, url))

    title = _first_field(f, "title") or rec["key"]
    add("title", title)
    authors = _bib_creators(rec["creators"], "author")
    if authors:
        add("author", authors)
    editors = _bib_creators(rec["creators"], "editor")
    if editors:
        add("editor", editors)

    type_name = rec["type"]
    if type_name in ("journalArticle", "magazineArticle", "newspaperArticle", "article"):
        add("journal", _first_field(f, "publicationTitle", "journalAbbreviation"))
    elif type_name == "bookSection":
        add("booktitle", _first_field(f, "bookTitle", "publicationTitle"))
    elif type_name == "conferencePaper":
        add(
            "booktitle",
            _first_field(f, "proceedingsTitle", "bookTitle", "conferenceName"),
        )
    elif type_name == "thesis":
        add("school", _first_field(f, "university", "publisher", "institution"))
        add("type", _first_field(f, "thesisType"))

    year = _extract_year(f)
    if year:
        add("year", year)
    add("volume", _first_field(f, "volume"))
    add("number", _first_field(f, "issue", "number", "reportNumber"))
    add("pages", _first_field(f, "pages"))
    add("publisher", _first_field(f, "publisher"))
    add("address", _first_field(f, "place"))
    add("edition", _first_field(f, "edition"))
    add("series", _first_field(f, "series"))
    if type_name == "report":
        add("institution", _first_field(f, "institution", "publisher"))
    add("doi", _first_field(f, "DOI"), url=True)
    add("isbn", _first_field(f, "ISBN"))
    add("issn", _first_field(f, "ISSN"))
    add("url", _first_field(f, "url"), url=True)
    add("abstract", _first_field(f, "abstractNote"))
    tags = sorted(set(rec.get("tags") or []))
    if tags:
        add("keywords", ", ".join(tags))
    add("language", _first_field(f, "language"))
    extra = _first_field(f, "extra")
    if extra and len(extra) <= 600:
        add("note", extra)
    if markdown_rel:
        add("file", markdown_rel, url=True)

    body = []
    for name, value, _is_url in fields:
        body.append(f"  {name} = {{{value}}}")
    return f"@{entry_type}{{{rec['citekey']},\n" + ",\n".join(body) + "\n}"


def _build_library_bib(
    records: dict[int, dict],
    attachments: list[dict],
    output_dir: Path,
) -> str:
    primary_md: dict[int, str] = {}
    for att in sorted(
        attachments, key=lambda a: (a["record_item_id"], a["file_key"].casefold())
    ):
        rid = att["record_item_id"]
        rel = att["output_rel"]
        if rid not in primary_md:
            primary_md[rid] = rel
    entries = []
    for rec in sorted(records.values(), key=lambda r: r["citekey"].casefold()):
        rel = primary_md.get(rec["item_id"])
        if rel and not (output_dir / rel).exists():
            rel = None
        entries.append(_bib_entry_for_record(rec, rel))
    return "\n\n".join(entries) + "\n"


def _build_index_tsv(
    attachments: list[dict],
    state_docs: dict[str, dict],
    output_dir: Path,
) -> str:
    header = [
        "citekey",
        "markdown",
        "title",
        "authors",
        "year",
        "item_type",
        "doi",
        "attachment_key",
        "pages",
        "ocr",
        "status",
    ]
    lines = ["\t".join(header)]
    for att in sorted(
        attachments,
        key=lambda a: (a["record"]["citekey"].casefold(), a["output_rel"]),
    ):
        rec = att["record"]
        f = rec["fields"]
        authors = [
            _normalize_creator_name(c)
            for c in rec["creators"]
            if c.get("type") in ("", "author")
        ]
        if not authors and rec["creators"]:
            authors = [_normalize_creator_name(c) for c in rec["creators"]]
        st = state_docs.get(att["attachment_key"], {})
        output_path = output_dir / att["output_rel"]
        markdown = att["output_rel"] if output_path.exists() else ""
        status = st.get("status") or ("pending" if not output_path.exists() else "ok")
        row = [
            rec["citekey"],
            markdown,
            _first_field(f, "title") or (Path(att["source_path"]).stem if att.get("source_path") else att["attachment_key"]),
            "; ".join(authors),
            _extract_year(f),
            rec["type"],
            _first_field(f, "DOI"),
            att["attachment_key"],
            str(st.get("page_count") or ""),
            str(st.get("ocr") or ""),
            str(status),
        ]
        row = [re.sub(r"[\t\r\n]+", " ", str(x)) for x in row]
        lines.append("\t".join(row))
    return "\n".join(lines) + "\n"


def _output_readme() -> str:
    return (
        "# Shadowshelf data\n\n"
        "This directory is generated by `shadowshelf` from local document libraries.\n"
        "It is intended to be read-only for OpenCode agents. Refresh it after\n"
        "library changes with:\n\n"
        "```sh\nshadowshelf update\n```\n\n"
        "Layout:\n\n"
        "- `zotero/<citekey>.md` — one Docling Markdown file per Zotero PDF\n"
        "  attachment (YAML frontmatter + structured text, LaTeX equations,\n"
        "  page-break markers, figure links and tables).\n"
        "- `zotero/assets/<citekey>/` — extracted figure PNGs with stable names\n"
        "  (`fig-p0004-001.png`) and optional OCR sidecars\n"
        "  (`fig-p0004-001.txt`) so figure text is searchable with `rg`.\n"
        "- `library.bib` — BibTeX metadata for all bibliographic Zotero items.\n"
        "- `index.tsv` — tab-separated index of PDF Markdown files and metadata.\n"
        "- `../state/` — small updater state and transient chunk cache (not\n"
        "  intended for searching).\n\n"
        "Search tips:\n\n"
        "```sh\n"
        "rg -n 'signal phrase' /mnt/d/val/note/shadowshelf/data/zotero\n"
        "rg -l 'concept A .* concept B' /mnt/d/val/note/shadowshelf/data/zotero\n"
        "fd -e md . /mnt/d/val/note/shadowshelf/data/zotero\n"
        "rg -n 'keyword' /mnt/d/val/note/shadowshelf/data/index.tsv /mnt/d/val/note/shadowshelf/data/library.bib\n"
        "```\n"
    )


# ---------------------------------------------------------------------------
# File helpers and worker


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        try:
            os.replace(tmp, path)
        except OSError:
            # Some Windows-backed filesystems dislike replace over an open file.
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
            os.rename(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _write_if_changed(path: Path, text: str) -> bool:
    try:
        if path.exists() and path.read_text(encoding="utf-8") == text:
            return False
    except OSError:
        pass
    _atomic_write_text(path, text)
    return True


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _pdf_page_count(path: Path) -> int:
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(path))
        try:
            return int(len(doc))
        finally:
            doc.close()
    except Exception:
        pass
    try:
        proc = subprocess.run(
            ["pdfinfo", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=30,
            check=False,
        )
        m = re.search(r"^Pages:\s*(\d+)", proc.stdout, re.MULTILINE)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 0


def _chunk_ranges(page_count: int, chunk_pages: int) -> list[tuple[int, int]]:
    if page_count <= 0:
        return [(1, 0)]
    step = max(1, int(chunk_pages))
    return [
        (first, min(page_count, first + step - 1))
        for first in range(1, page_count + 1, step)
    ]


def _chunk_filename(index: int, first: int, last: int) -> str:
    return f"chunk-{index:05d}-{first:06d}-{last:06d}.md"


_ASSET_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _chunk_asset_dir(chunk_path: Path) -> Path:
    return chunk_path.with_name(f"{chunk_path.stem}.assets")


def _chunk_asset_manifest(chunk_path: Path) -> Path:
    return chunk_path.with_suffix(".assets.json")


def _asset_name_for_rel(output_rel: str) -> str:
    return Path(output_rel).stem


def _asset_prefix_for_rel(output_rel: str) -> str:
    return f"assets/{_asset_name_for_rel(output_rel)}"


def _final_asset_dir(output_dir: Path, output_subdir: str, output_rel: str) -> Path:
    return output_dir / output_subdir / "assets" / _asset_name_for_rel(output_rel)


def _load_chunk_asset_manifest(chunk_path: Path) -> list[str]:
    manifest_path = _chunk_asset_manifest(chunk_path)
    try:
        obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"missing/invalid asset manifest {manifest_path.name}: {exc}")
    files = obj.get("files") if isinstance(obj, dict) else None
    if not isinstance(files, list):
        raise RuntimeError(f"invalid asset manifest {manifest_path.name}")
    asset_dir = _chunk_asset_dir(chunk_path)
    out: list[str] = []
    for raw in files:
        name = str(raw)
        if not _ASSET_FILE_RE.fullmatch(name) or name.startswith("."):
            raise RuntimeError(f"unsafe asset filename {name!r} in {manifest_path.name}")
        path = asset_dir / name
        try:
            ok = path.exists() and path.stat().st_size > 0
        except OSError:
            ok = False
        if not ok:
            raise RuntimeError(f"missing asset file {name} for {chunk_path.name}")
        out.append(name)
    return sorted(set(out))


def _validate_chunk_files(chunk_path: Path) -> bool:
    try:
        if not (chunk_path.exists() and chunk_path.stat().st_size > 0):
            return False
        _load_chunk_asset_manifest(chunk_path)
        return True
    except Exception:
        return False


def _assemble_chunk_assets(chunk_paths: list[Path], final_asset_dir: Path) -> int:
    files: dict[str, Path] = {}
    for cp in chunk_paths:
        for name in _load_chunk_asset_manifest(cp):
            if name in files:
                raise RuntimeError(f"duplicate figure asset filename {name}")
            files[name] = _chunk_asset_dir(cp) / name
    final_asset_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = final_asset_dir.with_name(
        f".{final_asset_dir.name}.tmp-{os.getpid()}-{time.time_ns()}"
    )
    try:
        if files:
            tmp.mkdir(parents=True, exist_ok=False)
            for name, src in sorted(files.items()):
                shutil.copy2(src, tmp / name)
            if final_asset_dir.exists():
                shutil.rmtree(final_asset_dir, ignore_errors=True)
            os.replace(tmp, final_asset_dir)
        else:
            if final_asset_dir.exists():
                shutil.rmtree(final_asset_dir, ignore_errors=True)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return len(files)


def _cleanup_orphan_assets(asset_root: Path, desired_names: set[str]) -> None:
    if not asset_root.exists():
        return
    for d in asset_root.iterdir():
        if not d.is_dir() or d.name in desired_names:
            continue
        try:
            entries = list(d.iterdir())
        except OSError:
            continue
        generated_only = all(
            p.is_file() and p.name.startswith("fig-") and p.suffix in (".png", ".txt")
            for p in entries
        )
        if generated_only or not entries:
            shutil.rmtree(d, ignore_errors=True)


def _prepare_chunks(
    state_dir: Path,
    attachment_key: str,
    *,
    source_path: str,
    source_size: int,
    source_mtime_ns: int,
    engine_version: str,
    page_count: int,
    chunk_pages: int,
    force: bool,
) -> tuple[Path, list[Path], list[tuple[int, int, int, Path]]]:
    """Prepare/resume transient chunk cache for one document.

    Returns (chunk_dir, ordered_paths, missing_tasks) where each missing task is
    (chunk_index, first_page, last_page, path). A chunk is only reusable when
    both its Markdown and figure/OCR asset files are intact.
    """
    ranges = _chunk_ranges(page_count, chunk_pages)
    chunk_dir = state_dir / "chunks" / attachment_key
    meta_path = chunk_dir / "chunk-meta.json"
    wanted = {
        "format": 2,
        "source_path": source_path,
        "source_size": int(source_size),
        "source_mtime_ns": int(source_mtime_ns),
        "engine_version": engine_version,
        "page_count": int(page_count),
        "chunk_pages": int(chunk_pages),
        "ranges": [list(r) for r in ranges],
    }
    reset = bool(force)
    if not reset:
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing != wanted:
                reset = True
        except Exception:
            reset = True
    if reset:
        shutil.rmtree(chunk_dir, ignore_errors=True)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        _write_if_changed(meta_path, json.dumps(wanted, sort_keys=True, indent=2) + "\n")
    else:
        chunk_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    missing: list[tuple[int, int, int, Path]] = []
    expected_names = {meta_path.name}
    for idx, (first, last) in enumerate(ranges):
        name = _chunk_filename(idx, first, last)
        path = chunk_dir / name
        paths.append(path)
        expected_names.add(name)
        expected_names.add(_chunk_asset_manifest(path).name)
        expected_names.add(_chunk_asset_dir(path).name)
        if not _validate_chunk_files(path):
            _safe_unlink(path)
            _safe_unlink(_chunk_asset_manifest(path))
            shutil.rmtree(_chunk_asset_dir(path), ignore_errors=True)
            missing.append((idx, first, last, path))
    if not reset:
        # Drop stray chunk files from an older interrupted layout.
        for p in list(chunk_dir.iterdir()):
            if p.name in expected_names:
                continue
            if p.name.startswith("chunk-"):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    _safe_unlink(p)
    return chunk_dir, paths, missing


class _WorkerProcess:
    _counter = 0
    _lock = threading.Lock()

    def __init__(self, state_dir: Path, args: argparse.Namespace, events: queue.Queue):
        with _WorkerProcess._lock:
            _WorkerProcess._counter += 1
            self.id = _WorkerProcess._counter
        self.events = events
        self.ready = threading.Event()
        self.fatal: str | None = None
        self.busy: dict | None = None
        log_dir = state_dir / "worker-logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"worker-{self.id}.log"
        self.log_fh = open(self.log_path, "a", encoding="utf-8", buffering=1)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().with_name("shadowshelf_docling_worker.py")),
            "--threads",
            str(max(1, int(args.threads))),
            "--ocr-lang",
            str(args.ocr_lang),
            "--formula-max-tokens",
            str(max(32, int(args.formula_max_tokens))),
        ]
        if args.no_ocr:
            cmd.append("--no-ocr")
        if args.no_formula:
            cmd.append("--no-formula")
        if getattr(args, "no_images", False):
            cmd.append("--no-images")
        tmp_dir = state_dir / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        env.setdefault("USE_HUB_KERNELS", "NO")
        env["TMPDIR"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["TMP"] = str(tmp_dir)
        env.setdefault("PYTHONUNBUFFERED", "1")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log_fh,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
            close_fds=True,
        )
        self.thread = threading.Thread(
            target=self._reader, args=(events,), daemon=True
        )
        self.thread.start()

    def _reader(self, events: queue.Queue) -> None:
        try:
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                typ = obj.get("type")
                if typ == "ready":
                    self.ready.set()
                elif typ == "fatal":
                    self.fatal = obj.get("error") or "worker fatal error"
                    self.ready.set()
                else:
                    events.put(("msg", self.id, obj))
        except Exception as exc:
            self.fatal = self.fatal or f"worker reader error: {exc}"
            self.ready.set()
        finally:
            events.put(("eof", self.id, None))

    def wait_ready(self, timeout: float = 600.0) -> None:
        if not self.ready.wait(timeout):
            raise TimeoutError(f"docling worker {self.id} did not become ready")
        if self.fatal:
            raise RuntimeError(self.fatal)

    def send(self, obj: dict) -> None:
        if self.proc.stdin is None:
            raise RuntimeError("worker stdin is closed")
        self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def stop(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=8)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
            except Exception:
                pass
        try:
            self.log_fh.close()
        except Exception:
            pass


class _DoclingPool:
    def __init__(
        self,
        args: argparse.Namespace,
        state_dir: Path,
        log_fn,
    ):
        self.args = args
        self.state_dir = state_dir
        self.log_fn = log_fn
        self.events: queue.Queue = queue.Queue()
        self.workers: dict[int, _WorkerProcess] = {}
        self.next_task_id = 0
        self.respawns = 0
        self.respawn_limit = 8

    def start(self, count: int) -> None:
        objs = []
        try:
            for _ in range(max(1, count)):
                objs.append(_WorkerProcess(self.state_dir, self.args, self.events))
            for w in objs:
                w.wait_ready(600.0)
                self.workers[w.id] = w
        except Exception:
            for w in objs:
                w.stop()
            raise

    def _respawn(self) -> _WorkerProcess | None:
        if self.respawns >= self.respawn_limit:
            return None
        self.respawns += 1
        try:
            w = _WorkerProcess(self.state_dir, self.args, self.events)
            w.wait_ready(600.0)
            self.workers[w.id] = w
            return w
        except Exception as exc:
            self.log_fn(f"WARN could not respawn docling worker: {exc}")
            return None

    def run(self, tasks: list[dict], on_result) -> None:
        pending = collections.deque(tasks)
        idle = collections.deque(self.workers.keys())
        busy: dict[int, dict] = {}

        def retire(wid: int) -> None:
            w = self.workers.pop(wid, None)
            if w is not None:
                try:
                    w.stop()
                except Exception:
                    pass
            try:
                idle.remove(wid)
            except ValueError:
                pass

        def dispatch() -> None:
            while pending and idle:
                wid = idle.popleft()
                w = self.workers.get(wid)
                if w is None or w.proc.poll() is not None:
                    continue
                task = dict(pending.popleft())
                task_id = self.next_task_id
                self.next_task_id += 1
                task["task_id"] = task_id
                req = {
                    "id": task_id,
                    "pdf": task["pdf"],
                    "first": int(task["first"]),
                    "last": int(task["last"]),
                    "out": str(task["out_path"]),
                    "asset_dir": task.get("asset_dir"),
                    "asset_rel_prefix": task.get("asset_rel_prefix"),
                    "image_ocr": bool(task.get("image_ocr", True)),
                    "ocr_lang": task.get("ocr_lang") or getattr(self.args, "ocr_lang", "eng+deu"),
                    "tesseract_cmd": task.get("tesseract_cmd") or getattr(self.args, "tesseract_cmd", "") or None,
                    "tessdata_prefix": task.get("tessdata_prefix") or getattr(self.args, "tessdata_prefix", "") or None,
                }
                try:
                    w.busy = task
                    busy[wid] = task
                    w.send(req)
                except Exception as exc:
                    busy.pop(wid, None)
                    w.busy = None
                    retire(wid)
                    on_result(task, {"ok": False, "error": f"failed to send chunk: {exc}"})

        dispatch()
        while busy or pending:
            if pending and idle:
                dispatch()
            if not busy and pending:
                w = self._respawn()
                if w is None:
                    while pending:
                        on_result(
                            pending.popleft(),
                            {"ok": False, "error": "no docling worker available"},
                        )
                    break
                idle.append(w.id)
                dispatch()
                continue
            if not busy and not pending:
                break
            try:
                kind, wid, obj = self.events.get(timeout=30.0)
            except queue.Empty:
                continue
            if kind == "msg":
                w = self.workers.get(wid)
                if w is None:
                    continue
                if not isinstance(obj, dict) or obj.get("type") != "result":
                    continue
                task = busy.pop(wid, None)
                w.busy = None
                if task is None:
                    continue
                if w.proc.poll() is None:
                    idle.append(wid)
                on_result(task, obj)
            elif kind == "eof":
                w = self.workers.pop(wid, None)
                if w is None:
                    continue
                task = busy.pop(wid, None)
                if task is not None:
                    w.busy = None
                    on_result(
                        task,
                        {
                            "ok": False,
                            "error": (
                                f"docling worker {wid} exited unexpectedly "
                                f"(code {w.proc.poll()})"
                            ),
                        },
                    )
                try:
                    idle.remove(wid)
                except ValueError:
                    pass
                try:
                    w.stop()
                except Exception:
                    pass
                if pending:
                    new_w = self._respawn()
                    if new_w is not None:
                        idle.append(new_w.id)
            dispatch()

    def shutdown(self) -> None:
        for w in list(self.workers.values()):
            try:
                w.stop()
            except Exception:
                pass
        self.workers.clear()


def _source_fingerprint(path: Path) -> tuple[int, int]:
    st = path.stat()
    return int(st.st_size), int(st.st_mtime_ns)


# ---------------------------------------------------------------------------
# Commands


def cmd_update(args: argparse.Namespace) -> int:
    _resolve_runtime(args)
    zotero_dir = Path(args.zotero_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    state_dir = Path(args.state_dir).expanduser()
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "chunks").mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / args.output_subdir).mkdir(parents=True, exist_ok=True)

    lock_path = state_dir / "update.lock"
    lock_fh = open(lock_path, "w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        _log("another shadowshelf operation is already running", quiet=args.quiet)
        lock_fh.close()
        return 3

    run_start = time.monotonic()
    started_at = _now_iso()
    engine_version = _engine_fingerprint(args)
    ocr_label = "docling-standard" if args.no_ocr else "docling-standard+tesseract"
    tmp_db_dir: Path | None = None
    snapshot_con: sqlite3.Connection | None = None
    state_con: sqlite3.Connection | None = None
    summary = {
        "extracted": 0,
        "metadata_updated": 0,
        "skipped": 0,
        "errors": 0,
        "missing": 0,
        "removed": 0,
        "jobs": 0,
        "chunks_converted": 0,
        "chunks_cached": 0,
    }
    _append_local_history(
        state_dir,
        "update_start",
        engine_version=engine_version,
        zotero_dir=str(zotero_dir),
        output_dir=str(output_dir),
        jobs=int(args.jobs),
        threads=int(args.threads),
        chunk_pages=int(args.chunk_pages),
        ocr=not bool(args.no_ocr),
        ocr_lang=args.ocr_lang,
        formula=not bool(args.no_formula),
        force=bool(args.force),
        started_at=started_at,
    )
    try:
        if not args.quiet:
            _log(f"snapshot Zotero DB from {zotero_dir}")
        tmp_db_dir, snapshot_con = _snapshot_zotero_db(zotero_dir, state_dir / "tmp")
        records, attachments, load_warnings = _load_library(snapshot_con, zotero_dir, args.output_subdir)
        snapshot_con.close()
        snapshot_con = None
        if tmp_db_dir:
            shutil.rmtree(tmp_db_dir, ignore_errors=True)
            tmp_db_dir = None
        state_con = _state_connect(state_dir)
        old_docs = _state_docs(state_con)
        old_output_rels = {k: v.get("output_rel") for k, v in old_docs.items()}
        for warning in load_warnings:
            if not args.quiet:
                _log(f"WARN {warning}")

        attachments_by_key = {a["attachment_key"]: a for a in attachments}
        desired_outputs = {a["output_rel"] for a in attachments}
        desired_asset_names = {_asset_name_for_rel(a["output_rel"]) for a in attachments}
        asset_root = output_dir / args.output_subdir / "assets"
        only_filter = {x.casefold() for x in (args.only or [])}

        def matches_only(att: dict) -> bool:
            if not only_filter:
                return True
            candidates = {
                att["attachment_key"].casefold(),
                att["record"]["key"].casefold(),
                att["record"]["citekey"].casefold(),
                att["file_key"].casefold(),
                Path(att["output_rel"]).name.casefold(),
            }
            return bool(candidates & only_filter)

        def make_row(
            att: dict,
            *,
            old: dict | None,
            status: str,
            error: str | None,
            source_path: str | None,
            source_size: int | None,
            source_mtime_ns: int | None,
            output_rel: str,
            metadata_hash: str,
            page_count: int | None,
            ocr: str | None,
            duration: float | None,
            chunks_done: int = 0,
            chunks_total: int = 0,
            engine: str | None = None,
        ) -> dict:
            return {
                "attachment_key": att["attachment_key"],
                "parent_key": att["record"]["key"],
                "item_key": att["record"]["key"],
                "source_path": source_path if source_path is not None else (old.get("source_path") if old else None),
                "source_size": source_size,
                "source_mtime_ns": source_mtime_ns,
                "engine_version": engine if engine is not None else (old.get("engine_version") if old else None),
                "status": status,
                "error": error,
                "output_rel": output_rel,
                "metadata_hash": metadata_hash,
                "page_count": page_count,
                "ocr": ocr,
                "duration": duration,
                "chunks_done": int(chunks_done or 0),
                "chunks_total": int(chunks_total or 0),
                "updated_at": _now_iso(),
            }

        extraction_plans: list[dict] = []
        compose_plan: list[dict] = []

        for att in attachments:
            att_key = att["attachment_key"]
            old = old_docs.get(att_key)
            meta = _metadata_for_attachment(att, zotero_dir)
            mhash = _metadata_hash(meta)
            output_path = output_dir / att["output_rel"]
            source_path = Path(att["source_path"]) if att.get("source_path") else None
            source_exists = bool(source_path and source_path.exists())
            if not source_exists:
                summary["missing"] += 1
                if matches_only(att):
                    row = make_row(
                        att,
                        old=old,
                        status="missing",
                        error="source PDF not found",
                        source_path=att.get("source_path"),
                        source_size=None,
                        source_mtime_ns=None,
                        output_rel=att["output_rel"],
                        metadata_hash=mhash,
                        page_count=old.get("page_count") if old else None,
                        ocr=old.get("ocr") if old else None,
                        duration=None,
                        engine=old.get("engine_version") if old else None,
                    )
                    _state_upsert(state_con, row)
                    state_con.commit()
                    old_docs[att_key] = row
                continue
            if not matches_only(att):
                continue
            assert source_path is not None
            size, mtime_ns = _source_fingerprint(source_path)
            can_reuse_source = (
                not args.force
                and old is not None
                and old.get("status") == "ok"
                and old.get("engine_version") == engine_version
                and old.get("source_size") == size
                and old.get("source_mtime_ns") == mtime_ns
            )
            existing_output = (
                _reusable_output_path(output_dir, old, output_path)
                if can_reuse_source
                else None
            )
            need_extract = not can_reuse_source or existing_output is None
            if need_extract:
                extraction_plans.append(
                    {
                        "att": att,
                        "meta": meta,
                        "mhash": mhash,
                        "old": old,
                        "source_path": str(source_path),
                        "source_size": size,
                        "source_mtime_ns": mtime_ns,
                        "output_path": output_path,
                    }
                )
                continue

            need_compose = (
                old.get("metadata_hash") != mhash
                or old.get("output_rel") != att["output_rel"]
            )
            if need_compose:
                body: str | None = None
                if existing_output is not None:
                    try:
                        body = _markdown_body(
                            existing_output.read_text(encoding="utf-8")
                        )
                    except OSError:
                        body = None
                if body is None:
                    extraction_plans.append(
                        {
                            "att": att,
                            "meta": meta,
                            "mhash": mhash,
                            "old": old,
                            "source_path": str(source_path),
                            "source_size": size,
                            "source_mtime_ns": mtime_ns,
                            "output_path": output_path,
                        }
                    )
                else:
                    compose_plan.append(
                        {
                            "att": att,
                            "meta": meta,
                            "mhash": mhash,
                            "old": old,
                            "body": body,
                            "output_path": output_path,
                        }
                    )
            else:
                summary["skipped"] += 1

        if args.limit is not None:
            extraction_plans = extraction_plans[: max(0, int(args.limit))]

        # Metadata-only changes: recompose from existing generated Markdown body,
        # never rerunning Docling.
        for plan in compose_plan:
            att = plan["att"]
            att_key = att["attachment_key"]
            try:
                text = _compose_markdown(
                    plan["meta"],
                    plan["body"],
                    plan["old"].get("engine_version") or engine_version,
                )
                _atomic_write_text(plan["output_path"], text)
                row = dict(plan["old"])
                row.update(
                    {
                        "parent_key": att["record"]["key"],
                        "item_key": att["record"]["key"],
                        "output_rel": att["output_rel"],
                        "metadata_hash": plan["mhash"],
                        "status": "ok",
                        "error": None,
                        "updated_at": _now_iso(),
                    }
                )
                _state_upsert(state_con, row)
                state_con.commit()
                old_docs[att_key] = row
                summary["metadata_updated"] += 1
            except Exception as exc:
                summary["errors"] += 1
                _append_local_history(
                    state_dir,
                    "metadata_error",
                    attachment_key=att_key,
                    citekey=att["record"]["citekey"],
                    output_rel=att["output_rel"],
                    error=f"{type(exc).__name__}: {exc}",
                    engine_version=engine_version,
                )
                _log(
                    f"ERROR composing {att_key}: {type(exc).__name__}: {exc}",
                    quiet=args.quiet,
                )

        # Plan chunks for documents that need Docling conversion.
        doc_runtime: dict[str, dict] = {}
        chunk_tasks: list[dict] = []
        ready_complete: list[str] = []
        for plan in extraction_plans:
            att = plan["att"]
            att_key = att["attachment_key"]
            source_path = Path(plan["source_path"])
            page_count = _pdf_page_count(source_path)
            old = plan["old"]
            chunk_dir, chunk_paths, missing = _prepare_chunks(
                state_dir,
                att_key,
                source_path=plan["source_path"],
                source_size=plan["source_size"],
                source_mtime_ns=plan["source_mtime_ns"],
                engine_version=engine_version,
                page_count=page_count,
                chunk_pages=args.chunk_pages,
                force=args.force,
            )
            asset_name = _asset_name_for_rel(att["output_rel"])
            asset_prefix = _asset_prefix_for_rel(att["output_rel"])
            rt = {
                "att": att,
                "meta": plan["meta"],
                "mhash": plan["mhash"],
                "source_path": plan["source_path"],
                "source_size": plan["source_size"],
                "source_mtime_ns": plan["source_mtime_ns"],
                "output_path": plan["output_path"],
                "page_count": page_count,
                "chunk_dir": chunk_dir,
                "chunk_paths": chunk_paths,
                "asset_name": asset_name,
                "asset_prefix": asset_prefix,
                "final_asset_dir": asset_root / asset_name,
                "chunks_total": len(chunk_paths),
                "chunks_done": len(chunk_paths) - len(missing),
                "duration": 0.0,
                "finalized": False,
            }
            doc_runtime[att_key] = rt
            row = make_row(
                att,
                old=old,
                status="in_progress",
                error=None,
                source_path=plan["source_path"],
                source_size=plan["source_size"],
                source_mtime_ns=plan["source_mtime_ns"],
                output_rel=att["output_rel"],
                metadata_hash=plan["mhash"],
                page_count=page_count,
                ocr=ocr_label,
                duration=None,
                chunks_done=rt["chunks_done"],
                chunks_total=rt["chunks_total"],
                engine=engine_version,
            )
            _state_upsert(state_con, row)
            state_con.commit()
            old_docs[att_key] = row
            if missing:
                for idx, first, last, path in missing:
                    chunk_tasks.append(
                        {
                            "att_key": att_key,
                            "chunk_index": idx,
                            "first": first,
                            "last": last,
                            "out_path": path,
                            "pdf": plan["source_path"],
                            "asset_dir": str(_chunk_asset_dir(path)),
                            "asset_rel_prefix": asset_prefix,
                            "image_ocr": not args.no_image_ocr,
                            "ocr_lang": args.ocr_lang,
                            "tesseract_cmd": args.tesseract_cmd or None,
                            "tessdata_prefix": args.tessdata_prefix or None,
                        }
                    )
            else:
                summary["chunks_cached"] += len(chunk_paths)
                ready_complete.append(att_key)

        doc_errors: set[str] = set()

        def mark_doc_error(rt: dict, err: str) -> None:
            att = rt["att"]
            key = att["attachment_key"]
            if key in doc_errors:
                return
            doc_errors.add(key)
            summary["errors"] += 1
            old = old_docs.get(key)
            row = make_row(
                att,
                old=old,
                status="error",
                error=err,
                source_path=rt["source_path"],
                source_size=rt["source_size"],
                source_mtime_ns=rt["source_mtime_ns"],
                output_rel=att["output_rel"],
                metadata_hash=rt["mhash"],
                page_count=rt["page_count"],
                ocr=ocr_label,
                duration=rt["duration"],
                chunks_done=rt["chunks_done"],
                chunks_total=rt["chunks_total"],
                engine=engine_version,
            )
            try:
                _state_upsert(state_con, row)
                state_con.commit()
                old_docs[key] = row
            except Exception:
                pass
            first_line = err.splitlines()[0] if err else "unknown error"
            _append_local_history(
                state_dir,
                "document_error",
                attachment_key=key,
                citekey=att["record"]["citekey"],
                output_rel=att["output_rel"],
                source_path=rt.get("source_path"),
                source_size=rt.get("source_size"),
                source_mtime_ns=rt.get("source_mtime_ns"),
                page_count=rt.get("page_count"),
                chunks_done=rt.get("chunks_done"),
                chunks_total=rt.get("chunks_total"),
                duration_seconds=round(float(rt.get("duration") or 0), 3),
                error=err,
                engine_version=engine_version,
                ocr=ocr_label,
            )
            _log(f"ERROR {att['record']['citekey']} ({key}): {first_line}", quiet=args.quiet)

        def finalize_doc(rt: dict) -> None:
            if rt["finalized"]:
                return
            att = rt["att"]
            key = att["attachment_key"]
            parts: list[str] = []
            for p in rt["chunk_paths"]:
                if not _validate_chunk_files(p):
                    raise RuntimeError(f"missing or invalid chunk files {p.name}")
                parts.append(p.read_text(encoding="utf-8").strip())
            body = "\n\n".join(x for x in parts if x) + "\n"
            text = _compose_markdown(rt["meta"], body, engine_version)
            _assemble_chunk_assets(rt["chunk_paths"], rt["final_asset_dir"])
            _atomic_write_text(rt["output_path"], text)
            old = old_docs.get(key)
            row = make_row(
                att,
                old=old,
                status="ok",
                error=None,
                source_path=rt["source_path"],
                source_size=rt["source_size"],
                source_mtime_ns=rt["source_mtime_ns"],
                output_rel=att["output_rel"],
                metadata_hash=rt["mhash"],
                page_count=rt["page_count"],
                ocr=ocr_label,
                duration=rt["duration"],
                chunks_done=rt["chunks_total"],
                chunks_total=rt["chunks_total"],
                engine=engine_version,
            )
            _state_upsert(state_con, row)
            state_con.commit()
            old_docs[key] = row
            rt["finalized"] = True
            shutil.rmtree(rt["chunk_dir"], ignore_errors=True)
            summary["extracted"] += 1
            _append_local_history(
                state_dir,
                "document_done",
                attachment_key=key,
                citekey=att["record"]["citekey"],
                output_rel=att["output_rel"],
                source_path=rt["source_path"],
                source_size=rt["source_size"],
                source_mtime_ns=rt["source_mtime_ns"],
                page_count=rt["page_count"],
                chunks_total=rt["chunks_total"],
                duration_seconds=round(float(rt["duration"]), 3),
                chars=len(text),
                engine_version=engine_version,
                ocr=ocr_label,
            )
            if args.verbose:
                _log(
                    f"[{summary['extracted']}/{len(extraction_plans)}] ok "
                    f"{att['record']['citekey']} {rt['page_count']}p {ocr_label} "
                    f"{rt['duration']:.1f}s",
                    quiet=args.quiet,
                )

        for key in ready_complete:
            rt = doc_runtime[key]
            try:
                finalize_doc(rt)
            except Exception as exc:
                mark_doc_error(rt, f"{type(exc).__name__}: {exc}")

        summary["jobs"] = len(extraction_plans)
        if chunk_tasks:
            if not args.quiet:
                _log(
                    f"converting {len(extraction_plans)} PDF(s), "
                    f"{len(chunk_tasks)} chunk(s) with {min(args.jobs, len(chunk_tasks))} "
                    "persistent Docling worker(s)"
                )
            tasks_done = 0
            total_tasks = len(chunk_tasks)
            last_progress = 0
            pool = _DoclingPool(
                args,
                state_dir,
                lambda m: _log(m, quiet=args.quiet),
            )
            try:
                pool.start(min(int(args.jobs), len(chunk_tasks)))

                def on_result(task: dict, result: dict) -> None:
                    nonlocal tasks_done, last_progress
                    tasks_done += 1
                    key = task["att_key"]
                    rt = doc_runtime[key]
                    if result.get("ok"):
                        out_path = Path(task["out_path"])
                        ok_file = _validate_chunk_files(out_path)
                        if not ok_file:
                            result = {
                                "ok": False,
                                "error": f"docling produced incomplete chunk output/assets for {task.get('chunk_index')}",
                            }
                    if result.get("ok"):
                        summary["chunks_converted"] += 1
                        _append_local_history(
                            state_dir,
                            "chunk_done",
                            attachment_key=key,
                            chunk_index=task.get("chunk_index"),
                            first=task.get("first"),
                            last=task.get("last"),
                            elapsed_seconds=round(
                                float(result.get("elapsed") or 0), 3
                            ),
                            chars=result.get("chars"),
                            figures=result.get("figures"),
                            perf=result.get("perf"),
                            engine_version=engine_version,
                        )
                        if key in doc_errors:
                            if not args.verbose and not args.quiet and (
                                tasks_done == total_tasks
                                or tasks_done - last_progress >= 25
                            ):
                                _log(
                                    f"chunks {tasks_done}/{total_tasks} "
                                    f"docs={summary['extracted']} errors={summary['errors']}"
                                )
                                last_progress = tasks_done
                            return
                        rt["duration"] += float(result.get("elapsed") or 0.0)
                        rt["chunks_done"] = min(
                            rt["chunks_total"], rt["chunks_done"] + 1
                        )
                        old = old_docs.get(key)
                        if old is not None:
                            row = dict(old)
                            row["chunks_done"] = rt["chunks_done"]
                            row["chunks_total"] = rt["chunks_total"]
                            row["duration"] = rt["duration"]
                            row["updated_at"] = _now_iso()
                            try:
                                _state_upsert(state_con, row)
                                state_con.commit()
                                old_docs[key] = row
                            except Exception:
                                pass
                        if rt["chunks_done"] >= rt["chunks_total"]:
                            try:
                                finalize_doc(rt)
                            except Exception as exc:
                                mark_doc_error(
                                    rt, f"{type(exc).__name__}: {exc}"
                                )
                    else:
                        err = result.get("error") or "unknown docling error"
                        _append_local_history(
                            state_dir,
                            "chunk_error",
                            attachment_key=key,
                            chunk_index=task.get("chunk_index"),
                            first=task.get("first"),
                            last=task.get("last"),
                            elapsed_seconds=round(
                                float(result.get("elapsed") or 0), 3
                            ),
                            error=err,
                            engine_version=engine_version,
                        )
                        mark_doc_error(rt, err)
                    if not args.verbose and not args.quiet and (
                        tasks_done == total_tasks
                        or tasks_done - last_progress >= 25
                    ):
                        _log(
                            f"chunks {tasks_done}/{total_tasks} "
                            f"docs={summary['extracted']} errors={summary['errors']}"
                        )
                        last_progress = tasks_done

                pool.run(chunk_tasks, on_result)
            finally:
                pool.shutdown()

        # Remove state rows, outputs, and chunk caches for attachments gone from Zotero.
        current_keys = set(attachments_by_key)
        for att_key, row in list(old_docs.items()):
            if att_key not in current_keys:
                rel = old_output_rels.get(att_key) or row.get("output_rel")
                if rel and rel not in desired_outputs:
                    _safe_unlink(output_dir / rel)
                    old_asset = _asset_name_for_rel(rel)
                    if old_asset not in desired_asset_names:
                        shutil.rmtree(asset_root / old_asset, ignore_errors=True)
                shutil.rmtree(state_dir / "chunks" / att_key, ignore_errors=True)
                state_con.execute(
                    "DELETE FROM docs WHERE attachment_key=?", (att_key,)
                )
                state_con.commit()
                del old_docs[att_key]
                summary["removed"] += 1

        # Remove old outputs when an attachment moved to a new citekey/path.
        for att in attachments:
            att_key = att["attachment_key"]
            old_rel = old_output_rels.get(att_key)
            if not old_rel:
                continue
            new_rel = att["output_rel"]
            if old_rel != new_rel and old_rel not in desired_outputs:
                if (output_dir / new_rel).exists():
                    _safe_unlink(output_dir / old_rel)
                    old_asset = _asset_name_for_rel(old_rel)
                    if old_asset not in desired_asset_names:
                        shutil.rmtree(asset_root / old_asset, ignore_errors=True)

        # Clean up stale chunk directories; keep error/in-progress caches for resume.
        chunks_root = state_dir / "chunks"
        if chunks_root.exists():
            for d in chunks_root.iterdir():
                if not d.is_dir():
                    continue
                key = d.name
                st = old_docs.get(key)
                if key not in current_keys:
                    shutil.rmtree(d, ignore_errors=True)
                elif st and st.get("status") == "ok":
                    shutil.rmtree(d, ignore_errors=True)

        # Remove orphan generated Markdown files from the source output dir.
        papers_dir = output_dir / args.output_subdir
        for p in papers_dir.glob("*.md"):
            rel = p.relative_to(output_dir).as_posix()
            if rel in desired_outputs:
                continue
            try:
                with p.open("r", encoding="utf-8", errors="replace") as fh:
                    head = fh.read(600)
            except OSError:
                continue
            if f"generator: {GENERATOR}" in head or "md_engine_version:" in head:
                _safe_unlink(p)

        _cleanup_orphan_assets(asset_root, desired_asset_names)

        # Refresh index / bibliography / README.
        state_con_updated = _state_docs(state_con)
        bib_text = _build_library_bib(records, attachments, output_dir)
        _write_if_changed(output_dir / "library.bib", bib_text)
        index_text = _build_index_tsv(attachments, state_con_updated, output_dir)
        _write_if_changed(output_dir / "index.tsv", index_text)
        _write_if_changed(output_dir / "README.md", _output_readme())

        elapsed = time.monotonic() - run_start
        summary["elapsed"] = round(elapsed, 1)
        summary["finished_at"] = _now_iso()
        for key, value in (
            ("last_started", started_at),
            ("last_finished", summary["finished_at"]),
            ("last_summary", json.dumps(summary, sort_keys=True)),
            ("zotero_dir", str(zotero_dir)),
            ("output_dir", str(output_dir)),
            ("state_dir", str(state_dir)),
            ("engine_version", engine_version),
        ):
            state_con.execute(
                "INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, value)
            )
        state_con.commit()
        _append_local_history(state_dir, "update_done", summary=summary)
        leftover_err = state_con.execute(
            "SELECT attachment_key, error FROM docs WHERE status='error' ORDER BY attachment_key"
        ).fetchall()
        _log(
            "update complete: "
            f"extracted={summary['extracted']} metadata_updated={summary['metadata_updated']} "
            f"skipped={summary['skipped']} missing={summary['missing']} "
            f"errors={summary['errors']} removed={summary['removed']} "
            f"chunks_converted={summary['chunks_converted']} "
            f"chunks_cached={summary['chunks_cached']} "
            f"elapsed={elapsed:.1f}s",
            quiet=args.quiet,
        )
        if leftover_err and not args.quiet:
            _log(
                f"{len(leftover_err)} document(s) still have errors; "
                "run `shadowshelf status` or re-run `shadowshelf update` to retry"
            )
        return 0
    except Exception as exc:
        _append_local_history(
            state_dir,
            "update_error",
            error=f"{type(exc).__name__}: {exc}",
            summary=summary,
        )
        _log(f"FATAL: {type(exc).__name__}: {exc}", quiet=args.quiet)
        return 1
    finally:
        try:
            if snapshot_con is not None:
                snapshot_con.close()
        except Exception:
            pass
        if tmp_db_dir:
            shutil.rmtree(tmp_db_dir, ignore_errors=True)
        try:
            if state_con is not None:
                state_con.close()
        except Exception:
            pass
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_fh.close()


def _remote_join(root: str, *parts: str) -> str:
    base = str(root).rstrip("/\\")
    for part in parts:
        base += "/" + str(part).lstrip("/\\")
    return base


def _ps_quote(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _ssh_base(args: argparse.Namespace) -> list[str]:
    # Let OpenSSH resolve the port from the host's ~/.ssh/config entry (or
    # its built-in default 22); no explicit -p override is needed here.
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(args.remote_connect_timeout)}",
        str(args.remote_host),
    ]


def _scp_base(args: argparse.Namespace) -> list[str]:
    return [
        "scp",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(args.remote_connect_timeout)}",
    ]


def _remote_command(args: argparse.Namespace, *tokens: str) -> str:
    script_path = _remote_join(args.remote_root, args.remote_script)
    base = (
        f"& {_ps_quote(args.remote_python)} -X utf8 {_ps_quote(script_path)}"
        f" --root {_ps_quote(args.remote_root)}"
    )
    # Our remote CLI expects the subcommand after global --root; tokens are
    # already subcommand flags/values, so build it explicitly below.
    return base


def _remote_cli_command(args: argparse.Namespace, subcommand: str, extra: list[str] | None = None) -> str:
    script_path = _remote_join(args.remote_root, args.remote_script)
    pieces = [
        "&",
        _ps_quote(args.remote_python),
        # Force UTF-8 stdio even on Windows legacy code pages so status/log
        # JSON containing unicode metadata or paths never crashes charmap.
        "-X",
        "utf8",
        _ps_quote(script_path),
        _ps_quote(subcommand),
        "--root",
        _ps_quote(args.remote_root),
    ]
    for tok in extra or []:
        pieces.append(_ps_quote(tok))
    return " ".join(pieces)


def _run_ssh_command(
    args: argparse.Namespace, command: str, *, timeout: float | None = None
) -> subprocess.CompletedProcess:
    t = timeout if timeout is not None else float(args.remote_command_timeout)
    return subprocess.run(
        _ssh_base(args) + [command],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=t,
        check=False,
    )


def _remote_json(
    args: argparse.Namespace,
    subcommand: str,
    extra: list[str] | None = None,
    *,
    timeout: float | None = None,
) -> dict:
    command = _remote_cli_command(args, subcommand, extra)
    proc = _run_ssh_command(args, command, timeout=timeout)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = detail[-1] if detail else f"ssh exit {proc.returncode}"
        raise RuntimeError(f"remote {subcommand} failed: {msg}")
    out = (proc.stdout or "").strip()
    if not out:
        raise RuntimeError(f"remote {subcommand} returned no output")
    for candidate in (out, out.splitlines()[-1]):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    raise RuntimeError(f"remote {subcommand} returned invalid JSON: {out[:300]}")


def _remote_status_call(
    args: argparse.Namespace, *, performance: bool = False
) -> dict:
    extra = ["--performance"] if performance else None
    try:
        return _remote_json(
            args,
            "status",
            extra,
            timeout=max(10, min(args.remote_command_timeout, 30)),
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _remote_mkdirs(args: argparse.Namespace) -> None:
    root = args.remote_root
    paths = [root] + [_remote_join(root, p) for p in ("incoming", "jobs", "out", "logs")]
    ps_paths = ",".join(_ps_quote(p) for p in paths)
    cmd = f"New-Item -ItemType Directory -Force -Path {ps_paths} | Out-Null"
    proc = _run_ssh_command(args, cmd)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise RuntimeError(
            "could not create remote shadowshelf directories: "
            + (detail[-1] if detail else f"ssh exit {proc.returncode}")
        )


def _run_scp(
    args: argparse.Namespace, sources: list[str], target: str, *, timeout: float = 1800.0
) -> None:
    proc = subprocess.run(
        _scp_base(args) + list(sources) + [target],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = detail[-1] if detail else f"scp exit {proc.returncode}"
        raise RuntimeError(msg)


def _merge_log_into_archive(target: Path, incoming: Path) -> None:
    """Merge a fetched append-only remote log into the permanent local archive.

    Uses the overlap between the cached prefix and the remote file so duplicate
    log lines inside a file are preserved, while existing local history also
    survives remote truncation/rotation/deletion.
    """
    def read_lines(path: Path) -> list[str]:
        if not path.exists():
            return []
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return [line.rstrip("\r\n") for line in fh]
        except OSError:
            return []

    local_lines = read_lines(target)
    incoming_lines = read_lines(incoming)
    if not incoming_lines:
        return
    overlap = 0
    max_overlap = min(len(local_lines), len(incoming_lines))
    for k in range(max_overlap, 0, -1):
        if local_lines[-k:] == incoming_lines[:k]:
            overlap = k
            break
    merged = local_lines + incoming_lines[overlap:]
    tmp_out = target.with_name(f".{target.name}.merge-{os.getpid()}-{time.time_ns()}")
    try:
        with open(tmp_out, "w", encoding="utf-8", newline="\n") as fh:
            for line in merged:
                fh.write(line + "\n")
        os.replace(tmp_out, target)
    finally:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass

def _archive_remote_logs(args: argparse.Namespace, state_dir: Path) -> list[str]:
    """Fetch cumulative remote logs into local state_dir/remote-logs/.

    Remote logs are append-only; merging into the local archive on each pull
    keeps a permanent local copy. Missing remote files (for example
    history.jsonl before the first event) are skipped without touching an
    existing local archive.
    """
    archive_dir = state_dir / "remote-logs"
    archive_dir.mkdir(parents=True, exist_ok=True)
    synced: list[str] = []
    for name in ("worker.log", "performance.jsonl", "history.jsonl"):
        remote = f"{args.remote_host}:{_remote_join(args.remote_root, 'logs', name)}"
        target = archive_dir / name
        tmp = archive_dir / f".{name}.tmp-{os.getpid()}-{time.time_ns()}"
        try:
            _run_scp(args, [remote], str(tmp), timeout=180.0)
            _merge_log_into_archive(target, tmp)
            synced.append(name)
        except Exception:
            pass
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
    return synced


def _upload_remote_scripts(args: argparse.Namespace) -> None:
    _remote_mkdirs(args)
    local_dir = Path(__file__).resolve().parent
    files = [
        str(local_dir / "shadowshelf_remote.py"),
        str(local_dir / "shadowshelf_docling_worker.py"),
    ]
    target = f"{args.remote_host}:{_remote_join(args.remote_root, '')}"
    _run_scp(args, files, target, timeout=120.0)


def _start_remote_worker(args: argparse.Namespace) -> dict:
    return _remote_json(
        args,
        "start",
        [
            "--workers",
            str(max(1, int(getattr(args, "remote_workers", 1)))),
            "--priority",
            str(getattr(args, "remote_priority", "below_normal") or "below_normal"),
        ],
        timeout=max(10, min(args.remote_command_timeout, 30)),
    )


def _remote_ack(args: argparse.Namespace, key: str, *, drop: bool = False) -> dict:
    return _remote_json(
        args, "drop" if drop else "ack", ["--key", key], timeout=max(10, min(args.remote_command_timeout, 30))
    )


def _acquire_update_lock(state_dir: Path):
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_fh = open(state_dir / "update.lock", "w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fh.close()
        return None
    return lock_fh


def _release_lock(lock_fh) -> None:
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        lock_fh.close()
    except Exception:
        pass


def _matches_only(att: dict, only_filter: set[str]) -> bool:
    if not only_filter:
        return True
    candidates = {
        att["attachment_key"].casefold(),
        att["record"]["key"].casefold(),
        att["record"]["citekey"].casefold(),
        att["file_key"].casefold(),
        Path(att["output_rel"]).name.casefold(),
    }
    return bool(candidates & only_filter)


# ---------------------------------------------------------------------------
# Single-file conversions


def _single_records_path(state_dir: Path) -> Path:
    return state_dir / "single" / "jobs.json"


def _load_single_records(state_dir: Path) -> dict[str, dict]:
    path = _single_records_path(state_dir)
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    jobs = obj.get("jobs") if isinstance(obj, dict) else None
    if not isinstance(jobs, dict):
        return {}
    return {
        str(k): dict(v)
        for k, v in jobs.items()
        if isinstance(v, dict)
    }


def _save_single_records(state_dir: Path, records: dict[str, dict]) -> None:
    payload = {
        "schema": "shadowshelf-single-jobs-v1",
        "updated_at": _now_iso(),
        "jobs": records,
    }
    _atomic_write_text(
        _single_records_path(state_dir),
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )


def _single_key(source_path: Path) -> str:
    resolved = str(Path(source_path).expanduser().resolve(strict=False))
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    return f"single-{digest}"


def _single_asset_name(source_path: Path) -> str:
    return _sanitize_filename(Path(source_path).stem, fallback="document")


def _single_destination(record: dict) -> dict:
    source_path = Path(str(record.get("source_path") or ""))
    asset_name = str(
        record.get("asset_name")
        or _single_asset_name(source_path)
    )
    output_dir = record.get("output_dir")
    base = Path(str(output_dir)) if output_dir else source_path.parent
    md_name = str(record.get("md_name") or f"{source_path.stem}.md")
    return {
        "base_dir": str(base),
        "markdown": str(base / md_name),
        "assets": str(base / "assets" / asset_name),
        "asset_name": asset_name,
    }


def _expand_single_inputs(
    inputs: list[str], cwd: Path
) -> tuple[list[Path], list[str]]:
    """Expand file arguments, directories and globs into absolute PDF paths.

    With no arguments, all ``*.pdf`` files in the invocation directory are
    selected, as requested for the default single-file workflow.
    """
    default_inputs = not inputs
    specs = list(inputs or [])
    files: list[Path] = []
    missing: list[str] = []
    seen: set[str] = set()
    if default_inputs:
        try:
            candidates = sorted(cwd.iterdir())
        except OSError:
            candidates = []
        for match in candidates:
            if match.is_file() and match.suffix.lower() == ".pdf":
                resolved = match.resolve(strict=False)
                seen.add(str(resolved))
                files.append(resolved)
        return files, missing
    for spec in specs:
        raw = Path(spec).expanduser()
        p = raw if raw.is_absolute() else (cwd / raw)
        text = str(p)
        has_glob = any(ch in text for ch in "*?[")
        if has_glob:
            try:
                matches = sorted(
                    m
                    for m in p.parent.iterdir()
                    if m.is_file()
                    and fnmatch.fnmatch(m.name.lower(), p.name.lower())
                )
            except OSError:
                matches = []
            matches = [
                m for m in matches if m.suffix.lower() == ".pdf"
            ]
        elif p.is_dir():
            matches = sorted(
                m
                for m in p.iterdir()
                if m.is_file() and m.suffix.lower() == ".pdf"
            )
        elif p.exists() and p.is_file():
            matches = [p] if p.suffix.lower() == ".pdf" else []
        else:
            matches = []
            missing.append(spec)
        if not matches:
            if spec not in missing:
                missing.append(spec)
            continue
        for match in matches:
            try:
                resolved = match.resolve(strict=False)
            except OSError:
                resolved = match.absolute()
            if match.is_file() and match.suffix.lower() == ".pdf":
                key = str(resolved)
                if key not in seen:
                    seen.add(key)
                    files.append(resolved)
    return files, missing


def _acquire_single_lock(state_dir: Path):
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_fh = open(state_dir / "single.lock", "w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fh.close()
        return None
    return lock_fh


def _single_record_for_source(
    source_path: Path,
    *,
    output_dir: Path | None,
    cwd: Path,
    asset_name: str,
) -> dict:
    dest = _single_destination(
        {
            "source_path": str(source_path),
            "output_dir": str(output_dir) if output_dir is not None else None,
            "asset_name": asset_name,
        }
    )
    return {
        "attachment_key": _single_key(source_path),
        "source_path": str(source_path),
        "source_name": source_path.name,
        "asset_name": asset_name,
        "md_name": f"{source_path.stem}.md",
        "output_dir": str(output_dir) if output_dir is not None else None,
        "cwd": str(cwd),
        "destination_md": dest["markdown"],
        "destination_assets": dest["assets"],
    }


def _remote_pipeline_config(args: argparse.Namespace) -> dict:
    return {
        "ocr": not bool(args.no_ocr),
        "ocr_lang": args.ocr_lang,
        "formula": not bool(args.no_formula),
        "formula_max_tokens": int(args.formula_max_tokens),
        "chunk_pages": int(args.remote_chunk_pages),
        "image_assets": not bool(args.no_images),
        "image_ocr": not bool(args.no_image_ocr),
        "device": args.remote_device,
        "threads": int(args.remote_threads),
        "batch_size": int(args.remote_batch_size),
        "tesseract_cmd": args.remote_tesseract_cmd or None,
        "tessdata_prefix": args.remote_tessdata_prefix or None,
    }


def _refresh_generated_outputs(
    args: argparse.Namespace,
    output_dir: Path,
    records: dict[int, dict],
    attachments: list[dict],
    state_con: sqlite3.Connection,
) -> None:
    state_docs = _state_docs(state_con)
    bib_text = _build_library_bib(records, attachments, output_dir)
    _write_if_changed(output_dir / "library.bib", bib_text)
    index_text = _build_index_tsv(attachments, state_docs, output_dir)
    _write_if_changed(output_dir / "index.tsv", index_text)
    _write_if_changed(output_dir / "README.md", _output_readme())


def cmd_push(args: argparse.Namespace) -> int:
    _resolve_runtime(args)
    zotero_dir = Path(args.zotero_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    state_dir = Path(args.state_dir).expanduser()
    if getattr(args, "history", None) is not None:
        _render_action_history(
            state_dir,
            as_json=bool(getattr(args, "json", False)),
            limit=int(args.history),
        )
        return 0
    state_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / args.output_subdir).mkdir(parents=True, exist_ok=True)
    lock_fh = _acquire_update_lock(state_dir)
    if lock_fh is None:
        _log("another shadowshelf operation is already running", quiet=args.quiet)
        _record_action_history(
            state_dir,
            "push",
            {"busy": 1, "sent": 0, "errors": 0},
            status="error",
        )
        return 3
    tmp_db_dir: Path | None = None
    snapshot_con: sqlite3.Connection | None = None
    state_con: sqlite3.Connection | None = None
    summary = {
        "sent": 0,
        "skipped_active": 0,
        "skipped_done": 0,
        "skipped": 0,
        "missing": 0,
        "errors": 0,
    }
    try:
        tmp_db_dir, snapshot_con = _snapshot_zotero_db(zotero_dir, state_dir / "tmp")
        records, attachments, warnings = _load_library(snapshot_con, zotero_dir, args.output_subdir)
        snapshot_con.close()
        snapshot_con = None
        if tmp_db_dir:
            shutil.rmtree(tmp_db_dir, ignore_errors=True)
            tmp_db_dir = None
        for warning in warnings:
            if not args.quiet:
                _log(f"WARN {warning}")
        state_con = _state_connect(state_dir)
        old_docs = _state_docs(state_con)
        engine_version = _engine_fingerprint(args)
        only_filter = {x.casefold() for x in (args.only or [])}
        output_subdir = args.output_subdir

        if not args.quiet:
            _log(f"connecting to {args.remote_host}:{args.remote_root}")
        _remote_mkdirs(args)
        _upload_remote_scripts(args)
        status = _remote_json(args, "status", timeout=max(10, min(args.remote_command_timeout, 30)))
        remote_jobs = {str(j.get("attachment_key")): j for j in status.get("jobs") or []}

        staging_dir = state_dir / "remote-staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        to_send: list[dict] = []
        for att in sorted(attachments, key=lambda a: (a["record"]["citekey"].casefold(), a["output_rel"])):
            if not _matches_only(att, only_filter):
                continue
            source_path = Path(att["source_path"]) if att.get("source_path") else None
            if not (source_path and source_path.exists()):
                summary["missing"] += 1
                continue
            size, mtime_ns = _source_fingerprint(source_path)
            old = old_docs.get(att["attachment_key"])
            output_path = output_dir / att["output_rel"]
            can_reuse_source = (
                not args.force
                and old is not None
                and old.get("status") == "ok"
                and old.get("engine_version") == engine_version
                and old.get("source_size") == size
                and old.get("source_mtime_ns") == mtime_ns
            )
            existing_output = (
                _reusable_output_path(output_dir, old, output_path)
                if can_reuse_source
                else None
            )
            need_extract = not can_reuse_source or existing_output is None
            if not need_extract:
                summary["skipped"] += 1
                continue
            rjob = remote_jobs.get(att["attachment_key"])
            if rjob:
                rstate = str(rjob.get("state") or "")
                if rstate in ("queued", "running"):
                    summary["skipped_active"] += 1
                    continue
                if rstate == "done":
                    same_job = (
                        rjob.get("engine_version") == engine_version
                        and rjob.get("source_size") == size
                        and rjob.get("source_mtime_ns") == mtime_ns
                    )
                    if same_job:
                        summary["skipped_done"] += 1
                        continue
                    # Stale completed remote output from an older source or
                    # pipeline version: discard it and upload current input.
                    try:
                        _remote_ack(args, att["attachment_key"], drop=True)
                    except Exception as exc:
                        if args.verbose:
                            _log(
                                f"WARN could not discard stale remote output {att['attachment_key']}: {exc}",
                                quiet=args.quiet,
                            )
            to_send.append({"att": att, "source_path": source_path, "size": size, "mtime_ns": mtime_ns})

        if args.limit is not None:
            to_send = to_send[: max(0, int(args.limit))]
        if not args.quiet:
            _log(
                f"push plan: {len(to_send)} PDF(s) to upload; "
                f"skipped_active={summary['skipped_active']} skipped_done={summary['skipped_done']} "
                f"skipped_ok={summary['skipped']}"
            )
        started_once = False
        for idx, item in enumerate(to_send, 1):
            att = item["att"]
            key = att["attachment_key"]
            source_path = item["source_path"]
            try:
                page_count = _pdf_page_count(source_path)
                manifest = {
                    "attachment_key": key,
                    "citekey": att["record"]["citekey"],
                    "asset_name": _asset_name_for_rel(att["output_rel"]),
                    "source_name": source_path.name,
                    "source_size": item["size"],
                    "source_mtime_ns": item["mtime_ns"],
                    "page_count": page_count,
                    "engine_version": engine_version,
                    "queued_at": _now_iso(),
                    "kind": "zotero",
                    "priority": int(getattr(args, "remote_zotero_priority", 10)),
                    "pipeline": _remote_pipeline_config(args),
                }
                manifest_path = staging_dir / f"{key}.json"
                _atomic_write_text(
                    manifest_path,
                    json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                )
                remote_incoming = _remote_join(args.remote_root, "incoming")
                # PDF first, manifest last so the worker never sees a manifest
                # before its complete PDF exists.
                _run_scp(
                    args,
                    [str(source_path)],
                    f"{args.remote_host}:{_remote_join(remote_incoming, f'{key}.pdf')}",
                )
                _run_scp(
                    args,
                    [str(manifest_path)],
                    f"{args.remote_host}:{_remote_join(remote_incoming, f'{key}.json')}",
                    timeout=120.0,
                )
                _safe_unlink(manifest_path)
                summary["sent"] += 1
                if not started_once:
                    try:
                        _start_remote_worker(args)
                        started_once = True
                    except Exception as exc:
                        _log(f"WARN could not start remote worker: {exc}", quiet=args.quiet)
                if args.verbose:
                    _log(f"[{idx}/{len(to_send)}] sent {att['record']['citekey']} ({key}) {page_count}p", quiet=args.quiet)
            except Exception as exc:
                summary["errors"] += 1
                _log(f"ERROR push {key}: {type(exc).__name__}: {exc}", quiet=args.quiet)
        if summary["sent"] and not started_once:
            try:
                _start_remote_worker(args)
            except Exception as exc:
                summary["errors"] += 1
                _log(f"ERROR starting remote worker: {exc}", quiet=args.quiet)
        elif summary["sent"]:
            # Race-safe: ensure a worker is still alive after uploads finish.
            try:
                started = _start_remote_worker(args)
                if args.verbose and not started.get("running"):
                    _log("WARN remote worker did not report running", quiet=args.quiet)
            except Exception as exc:
                _log(f"WARN could not re-check remote worker: {exc}", quiet=args.quiet)
        else:
            remote_pending = any(
                str(job.get("state")) in ("queued", "running")
                for job in (status.get("jobs") or [])
            )
            if remote_pending:
                # No new PDFs were uploaded, but queued/running work remains
                # (for example after a server reboot killed detached workers).
                try:
                    started = _start_remote_worker(args)
                    if not args.quiet and int(started.get("started") or 0) > 0:
                        _log(
                            f"restarted remote workers: started={started.get('started')} "
                            f"running={started.get('running')}",
                            quiet=args.quiet,
                        )
                except Exception as exc:
                    summary["errors"] += 1
                    _log(
                        f"ERROR starting remote worker for queued work: {exc}",
                        quiet=args.quiet,
                    )
        try:
            state_con.execute(
                "INSERT OR REPLACE INTO meta(key,value) VALUES('last_push',?)",
                (json.dumps({"at": _now_iso(), **summary}, sort_keys=True),),
            )
            state_con.commit()
        except Exception:
            pass
        _log(
            "push complete: "
            f"sent={summary['sent']} skipped_active={summary['skipped_active']} "
            f"skipped_done={summary['skipped_done']} skipped_ok={summary['skipped']} "
            f"missing={summary['missing']} errors={summary['errors']}",
            quiet=args.quiet,
        )
        if summary["skipped_done"] and not args.quiet:
            _log(f"{summary['skipped_done']} completed conversion(s) waiting on server; run `shadowshelf pull`")
        _record_action_history(
            state_dir,
            "push",
            summary,
            status="ok" if summary["errors"] == 0 else "error",
        )
        rc = 0 if summary["errors"] == 0 else 1
        if getattr(args, "watch", False):
            _run_watch_status(args)
        return rc
    except Exception as exc:
        _log(f"FATAL: {type(exc).__name__}: {exc}", quiet=args.quiet)
        summary["errors"] += 1
        _record_action_history(state_dir, "push", summary, status="error")
        return 1
    finally:
        try:
            if snapshot_con is not None:
                snapshot_con.close()
        except Exception:
            pass
        if tmp_db_dir:
            shutil.rmtree(tmp_db_dir, ignore_errors=True)
        try:
            if state_con is not None:
                state_con.close()
        except Exception:
            pass
        _release_lock(lock_fh)


def _extract_assets_zip(zip_path: Path, extract_dir: Path) -> list[str]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                raw = info.filename.replace("\\", "/")
                if info.is_dir() or "/" in raw or raw in ("", ".", ".."):
                    raise RuntimeError(f"unsafe path in assets archive: {info.filename!r}")
                if (
                    not _ASSET_FILE_RE.fullmatch(raw)
                    or raw.startswith(".")
                    or not raw.startswith("fig-")
                    or not raw.endswith((".png", ".txt"))
                ):
                    raise RuntimeError(f"unsafe asset filename in archive: {raw!r}")
                if info.file_size > 256 * 1024 * 1024:
                    raise RuntimeError(f"asset too large in archive: {raw!r}")
                target = extract_dir / raw
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                names.append(raw)
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"invalid assets archive {zip_path.name}: {exc}")
    return sorted(names)


def _replace_local_asset_dir(target: Path, source: Path) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    files = [p for p in source.iterdir() if p.is_file()] if source.exists() else []
    tmp = target.with_name(f".{target.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        if files:
            tmp.mkdir(parents=True, exist_ok=False)
            for src in files:
                shutil.copy2(src, tmp / src.name)
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            os.replace(tmp, target)
        else:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return len(files)


def cmd_pull(args: argparse.Namespace) -> int:
    _resolve_runtime(args)
    zotero_dir = Path(args.zotero_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    state_dir = Path(args.state_dir).expanduser()
    if getattr(args, "history", None) is not None:
        _render_action_history(
            state_dir,
            as_json=bool(getattr(args, "json", False)),
            limit=int(args.history),
        )
        return 0
    state_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / args.output_subdir).mkdir(parents=True, exist_ok=True)
    lock_fh = _acquire_update_lock(state_dir)
    if lock_fh is None:
        _log("another shadowshelf operation is already running", quiet=args.quiet)
        _record_action_history(
            state_dir,
            "pull",
            {"busy": 1, "pulled": 0, "errors": 0},
            status="error",
        )
        return 3
    tmp_db_dir: Path | None = None
    snapshot_con: sqlite3.Connection | None = None
    state_con: sqlite3.Connection | None = None
    fetch_dir = state_dir / "remote-fetch"
    summary = {
        "pulled": 0,
        "skipped_stale": 0,
        "skipped_conflict": 0,
        "errors": 0,
        "remote_done": 0,
    }
    try:
        tmp_db_dir, snapshot_con = _snapshot_zotero_db(zotero_dir, state_dir / "tmp")
        records, attachments, warnings = _load_library(snapshot_con, zotero_dir, args.output_subdir)
        snapshot_con.close()
        snapshot_con = None
        if tmp_db_dir:
            shutil.rmtree(tmp_db_dir, ignore_errors=True)
            tmp_db_dir = None
        for warning in warnings:
            if not args.quiet:
                _log(f"WARN {warning}")
        state_con = _state_connect(state_dir)
        old_docs = _state_docs(state_con)
        engine_version = _engine_fingerprint(args)
        ocr_label = "docling-standard" if args.no_ocr else "docling-standard+tesseract"
        attachments_by_key = {a["attachment_key"]: a for a in attachments}
        desired_outputs = {a["output_rel"] for a in attachments}
        desired_asset_names = {_asset_name_for_rel(a["output_rel"]) for a in attachments}
        asset_root = output_dir / args.output_subdir / "assets"
        only_filter = {x.casefold() for x in (args.only or [])}
        status = _remote_json(args, "status", timeout=max(10, min(args.remote_command_timeout, 30)))
        done_jobs = [
            j
            for j in (status.get("jobs") or [])
            if str(j.get("state")) == "done"
            and not (
                str(j.get("kind") or "") == "single" or j.get("single")
            )
        ]
        summary["remote_done"] = len(done_jobs)
        if args.limit is not None:
            done_jobs = done_jobs[: max(0, int(args.limit))]
        fetch_dir.mkdir(parents=True, exist_ok=True)
        for job in sorted(done_jobs, key=lambda j: str(j.get("attachment_key"))):
            key = str(job.get("attachment_key") or "")
            try:
                if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
                    raise ValueError(f"invalid remote key {key!r}")
                att = attachments_by_key.get(key)
                if att is None:
                    try:
                        _remote_ack(args, key, drop=True)
                    except Exception:
                        pass
                    summary["skipped_stale"] += 1
                    continue
                if only_filter and not _matches_only(att, only_filter):
                    continue
                source_path = Path(att["source_path"]) if att.get("source_path") else None
                source_ok = bool(source_path and source_path.exists())
                if source_ok:
                    size, mtime_ns = _source_fingerprint(source_path)
                else:
                    size = mtime_ns = None
                if (
                    job.get("engine_version") != engine_version
                    or not source_ok
                    or job.get("source_size") != size
                    or job.get("source_mtime_ns") != mtime_ns
                ):
                    # Stale output: discard it so a future push can send the
                    # current source with the current pipeline.
                    try:
                        _remote_ack(args, key, drop=True)
                    except Exception:
                        pass
                    summary["skipped_stale"] += 1
                    if not args.quiet:
                        _log(f"WARN discarding stale remote output for {key}")
                    continue
                remote_out = _remote_join(args.remote_root, "out", f"{key}.md")
                local_tmp = fetch_dir / f"{key}.md"
                _run_scp(
                    args,
                    [f"{args.remote_host}:{remote_out}"],
                    str(local_tmp),
                    timeout=600.0,
                )
                body = local_tmp.read_text(encoding="utf-8", errors="replace")
                assets_zip_name = str(job.get("assets_zip") or f"{key}.assets.zip")
                remote_zip = _remote_join(args.remote_root, "out", assets_zip_name)
                local_zip = fetch_dir / f"{key}.assets.zip"
                _run_scp(
                    args,
                    [f"{args.remote_host}:{remote_zip}"],
                    str(local_zip),
                    timeout=600.0,
                )
                extract_dir = fetch_dir / f"{key}.assets"
                shutil.rmtree(extract_dir, ignore_errors=True)
                _extract_assets_zip(local_zip, extract_dir)
                meta = _metadata_for_attachment(att, zotero_dir)
                mhash = _metadata_hash(meta)
                text = _compose_markdown(meta, body, engine_version)
                output_path = output_dir / att["output_rel"]
                final_asset_dir = _final_asset_dir(
                    output_dir, args.output_subdir, att["output_rel"]
                )
                _replace_local_asset_dir(final_asset_dir, extract_dir)
                _atomic_write_text(output_path, text)
                row = {
                    "attachment_key": key,
                    "parent_key": att["record"]["key"],
                    "item_key": att["record"]["key"],
                    "source_path": str(source_path),
                    "source_size": size,
                    "source_mtime_ns": mtime_ns,
                    "engine_version": engine_version,
                    "status": "ok",
                    "error": None,
                    "output_rel": att["output_rel"],
                    "metadata_hash": mhash,
                    "page_count": int(job.get("page_count") or _pdf_page_count(source_path)),
                    "ocr": ocr_label,
                    "duration": float(job.get("duration") or 0.0),
                    "chunks_done": int(job.get("chunks_done") or job.get("chunks_total") or 0),
                    "chunks_total": int(job.get("chunks_total") or job.get("chunks_done") or 0),
                    "updated_at": _now_iso(),
                }
                old = old_docs.get(key)
                old_rel = old.get("output_rel") if old else None
                _state_upsert(state_con, row)
                state_con.commit()
                old_docs[key] = row
                if old_rel and old_rel != att["output_rel"] and old_rel not in desired_outputs:
                    _safe_unlink(output_dir / old_rel)
                    old_asset = _asset_name_for_rel(old_rel)
                    if old_asset not in desired_asset_names:
                        shutil.rmtree(asset_root / old_asset, ignore_errors=True)
                shutil.rmtree(state_dir / "chunks" / key, ignore_errors=True)
                try:
                    _remote_ack(args, key, drop=False)
                except Exception as exc:
                    if not args.quiet:
                        _log(f"WARN fetched {key} but could not ack server: {exc}")
                try:
                    local_tmp.unlink()
                except OSError:
                    pass
                summary["pulled"] += 1
                if args.verbose or (not args.quiet and summary["pulled"] % 10 == 0):
                    _log(
                        f"pulled {att['record']['citekey']} ({key}) "
                        f"{int(job.get('page_count') or 0)}p",
                        quiet=args.quiet,
                    )
            except Exception as exc:
                summary["errors"] += 1
                _log(f"ERROR pull {key}: {type(exc).__name__}: {exc}", quiet=args.quiet)
        shutil.rmtree(fetch_dir, ignore_errors=True)
        try:
            synced_logs = _archive_remote_logs(args, state_dir)
            if args.verbose and synced_logs:
                _log(
                    f"archived remote logs: {', '.join(synced_logs)}",
                    quiet=args.quiet,
                )
        except Exception as exc:
            if args.verbose:
                _log(f"WARN could not archive remote logs: {exc}", quiet=args.quiet)
        _cleanup_orphan_assets(asset_root, desired_asset_names)
        _refresh_generated_outputs(args, output_dir, records, attachments, state_con)
        try:
            state_con.execute(
                "INSERT OR REPLACE INTO meta(key,value) VALUES('last_pull',?)",
                (json.dumps({"at": _now_iso(), **summary}, sort_keys=True),),
            )
            state_con.execute(
                "INSERT OR REPLACE INTO meta(key,value) VALUES('last_pull_finished',?)",
                (_now_iso(),),
            )
            state_con.commit()
        except Exception:
            pass
        _log(
            "pull complete: "
            f"pulled={summary['pulled']} skipped_stale={summary['skipped_stale']} "
            f"errors={summary['errors']} remote_done={summary['remote_done']}",
            quiet=args.quiet,
        )
        _record_action_history(
            state_dir,
            "pull",
            summary,
            status="ok" if summary["errors"] == 0 else "error",
        )
        return 0 if summary["errors"] == 0 else 1
    except Exception as exc:
        _log(f"FATAL: {type(exc).__name__}: {exc}", quiet=args.quiet)
        summary["errors"] += 1
        _record_action_history(state_dir, "pull", summary, status="error")
        return 1
    finally:
        shutil.rmtree(fetch_dir, ignore_errors=True)
        try:
            if snapshot_con is not None:
                snapshot_con.close()
        except Exception:
            pass
        if tmp_db_dir:
            shutil.rmtree(tmp_db_dir, ignore_errors=True)
        try:
            if state_con is not None:
                state_con.close()
        except Exception:
            pass
        _release_lock(lock_fh)


def _style_fns():
    color = _status_use_color()

    def c(text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if color else text

    return {
        "plain": lambda s: str(s),
        "bold": lambda s: c(str(s), "1"),
        "dim": lambda s: c(str(s), "90"),
        "red": lambda s: c(str(s), "31"),
        "green": lambda s: c(str(s), "32"),
        "yellow": lambda s: c(str(s), "33"),
        "cyan": lambda s: c(str(s), "36"),
        "magenta": lambda s: c(str(s), "35"),
    }


def _single_style_fns():
    return _style_fns()


def _render_single_job_line(job: dict, style: dict) -> str:
    state = str(job.get("state") or "unknown")
    symbol_map = {
        "running": ("◐", style["cyan"]),
        "queued": ("○", style["yellow"]),
        "paused": ("○", style["yellow"]),
        "done": ("⇣", style["magenta"]),
        "pulled": ("✓", style["green"]),
        "error": ("✗", style["red"]),
        "stale": ("✗", style["red"]),
    }
    symbol, paint = symbol_map.get(state, ("●", style["yellow"]))
    parts = [
        paint(symbol),
        style["bold"](str(job.get("attachment_key") or "")),
        str(job.get("source_name") or Path(str(job.get("source_path") or "")).name),
        paint(state),
    ]
    chunks_total = int(job.get("chunks_total") or 0)
    if chunks_total:
        chunks_done = int(job.get("chunks_done") or 0)
        parts.append(f"chunks {chunks_done}/{chunks_total}")
    pages_total = int(job.get("pages_total") or 0)
    if pages_total:
        pages_done = int(job.get("pages_done") or 0)
        pct = 100.0 * pages_done / pages_total if pages_total else 0.0
        parts.append(
            f"{_status_bar(pages_done, pages_total, 14)} "
            f"{pages_done}/{pages_total}p ({pct:.1f}%)"
        )
    if job.get("priority") is not None:
        parts.append(style["dim"](f"p{job.get('priority')}"))
    line = "  " + "  ".join(parts)
    destination_md = job.get("destination_md")
    if destination_md:
        line += "\n      " + style["dim"]("→ " + str(destination_md))
    if job.get("destination_assets"):
        line += "\n      " + style["dim"]("assets " + str(job.get("destination_assets")))
    if job.get("error"):
        err = str(job.get("error")).splitlines()[0]
        line += "\n      " + style["red"]("✗ " + err)
    return line


def cmd_single_push(args: argparse.Namespace) -> int:
    _resolve_runtime(args)
    state_dir = Path(args.state_dir).expanduser()
    as_json = bool(getattr(args, "json", False))
    if getattr(args, "history", None) is not None:
        _render_action_history(
            state_dir,
            as_json=as_json,
            limit=int(args.history),
        )
        return 0
    state_dir.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    lock_fh = _acquire_single_lock(state_dir)
    if lock_fh is None:
        summary = {
            "busy": 1,
            "sent": 0,
            "skipped_active": 0,
            "skipped_done": 0,
            "missing": 0,
            "errors": 0,
        }
        payload = {
            "schema": "shadowshelf-single-push-v1",
            "generated_at": _now_iso(),
            "cwd": str(cwd),
            "output_dir": None,
            "summary": summary,
            "jobs": [],
            "missing": [],
            "error": "another single operation is already running",
        }
        _record_action_history(state_dir, "single push", summary, status="error")
        if as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print("shadowshelf single push  " + _single_style_fns()["red"]("✗ busy"))
        return 3
    summary = {
        "sent": 0,
        "skipped_active": 0,
        "skipped_done": 0,
        "missing": 0,
        "errors": 0,
    }
    items: list[dict] = []
    missing: list[str] = []
    warnings: list[str] = []
    output_path: Path | None = None
    try:
        files, missing = _expand_single_inputs(
            list(getattr(args, "files", None) or []), cwd
        )
        summary["missing"] = len(missing)
        if getattr(args, "output", None):
            op = Path(args.output).expanduser()
            if not op.is_absolute():
                op = cwd / op
            output_path = op.resolve(strict=False)
        if not files:
            summary["errors"] += 1
            payload = {
                "schema": "shadowshelf-single-push-v1",
                "generated_at": _now_iso(),
                "cwd": str(cwd),
                "output_dir": str(output_path) if output_path else None,
                "summary": summary,
                "jobs": items,
                "missing": missing,
                "warnings": warnings,
                "error": "no PDF input files found",
            }
            _record_action_history(
                state_dir,
                "single push",
                summary,
                status="error",
                details={"cwd": str(cwd), "output_dir": str(output_path) if output_path else None},
            )
            if as_json:
                print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
            else:
                st = _single_style_fns()
                print(st["bold"](st["cyan"]("shadowshelf single push")))
                print("  " + st["red"]("✗ no PDF input files found"))
                for spec in missing:
                    print("  " + st["red"]("✗ missing ") + str(spec))
            return 1

        engine_version = _engine_fingerprint(args)
        records = _load_single_records(state_dir)
        records_changed = False
        _remote_mkdirs(args)
        _upload_remote_scripts(args)
        status = _remote_json(
            args, "status", timeout=max(10, min(args.remote_command_timeout, 30))
        )
        remote_jobs = {
            str(j.get("attachment_key")): j for j in (status.get("jobs") or [])
        }
        staging_dir = state_dir / "remote-staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        remote_incoming = _remote_join(args.remote_root, "incoming")

        for source_path in files:
            key = _single_key(source_path)
            asset_name = _single_asset_name(source_path)
            record = _single_record_for_source(
                source_path,
                output_dir=output_path,
                cwd=cwd,
                asset_name=asset_name,
            )
            dest = {
                "md": record["destination_md"],
                "assets": record["destination_assets"],
            }
            try:
                size, mtime_ns = _source_fingerprint(source_path)
                page_count = _pdf_page_count(source_path)
                record.update(
                    {
                        "source_size": size,
                        "source_mtime_ns": mtime_ns,
                        "page_count": page_count,
                        "engine_version": engine_version,
                        "priority": int(
                            getattr(args, "remote_single_priority", 100)
                        ),
                    }
                )
                rjob = remote_jobs.get(key)
                rstate = str((rjob or {}).get("state") or "")
                if rjob and rstate in ("queued", "running"):
                    summary["skipped_active"] += 1
                    old_rec = records.get(key)
                    if old_rec is None:
                        record["status"] = rstate
                        records[key] = record
                        records_changed = True
                    items.append(
                        {
                            "attachment_key": key,
                            "source_path": str(source_path),
                            "source_name": source_path.name,
                            "page_count": page_count,
                            "priority": record["priority"],
                            "status": "skipped_active",
                            "destination_md": record["destination_md"],
                            "destination_assets": record["destination_assets"],
                        }
                    )
                    continue
                if rjob and rstate == "done":
                    same_job = (
                        rjob.get("engine_version") == engine_version
                        and rjob.get("source_size") == size
                        and rjob.get("source_mtime_ns") == mtime_ns
                    )
                    if same_job:
                        summary["skipped_done"] += 1
                        old_rec = records.get(key)
                        if old_rec is None:
                            record["status"] = "done"
                            records[key] = record
                            records_changed = True
                        items.append(
                            {
                                "attachment_key": key,
                                "source_path": str(source_path),
                                "source_name": source_path.name,
                                "page_count": page_count,
                                "priority": record["priority"],
                                "status": "skipped_done",
                                "destination_md": record["destination_md"],
                                "destination_assets": record["destination_assets"],
                            }
                        )
                        continue
                    try:
                        _remote_ack(args, key, drop=True)
                    except Exception as exc:
                        warnings.append(f"could not discard stale {key}: {exc}")
                elif rjob and rstate == "error":
                    try:
                        _remote_ack(args, key, drop=True)
                    except Exception as exc:
                        warnings.append(f"could not discard failed {key}: {exc}")

                manifest = {
                    "attachment_key": key,
                    "citekey": asset_name,
                    "asset_name": asset_name,
                    "source_name": source_path.name,
                    "source_path": str(source_path),
                    "output_dir": str(output_path) if output_path else None,
                    "cwd": str(cwd),
                    "source_size": size,
                    "source_mtime_ns": mtime_ns,
                    "page_count": page_count,
                    "engine_version": engine_version,
                    "queued_at": _now_iso(),
                    "kind": "single",
                    "single": True,
                    "priority": int(getattr(args, "remote_single_priority", 100)),
                    "pipeline": _remote_pipeline_config(args),
                }
                manifest_path = staging_dir / f"{key}.json"
                _atomic_write_text(
                    manifest_path,
                    json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)
                    + "\n",
                )
                _run_scp(
                    args,
                    [str(source_path)],
                    f"{args.remote_host}:{_remote_join(remote_incoming, f'{key}.pdf')}",
                )
                _run_scp(
                    args,
                    [str(manifest_path)],
                    f"{args.remote_host}:{_remote_join(remote_incoming, f'{key}.json')}",
                    timeout=120.0,
                )
                _safe_unlink(manifest_path)
                record.update(
                    {
                        "status": "queued",
                        "queued_at": manifest["queued_at"],
                        "pushed_at": _now_iso(),
                        "pulled_at": None,
                    }
                )
                records[key] = record
                records_changed = True
                summary["sent"] += 1
                items.append(
                    {
                        "attachment_key": key,
                        "source_path": str(source_path),
                        "source_name": source_path.name,
                        "page_count": page_count,
                        "priority": manifest["priority"],
                        "status": "queued",
                        "destination_md": record["destination_md"],
                        "destination_assets": record["destination_assets"],
                    }
                )
            except Exception as exc:
                summary["errors"] += 1
                items.append(
                    {
                        "attachment_key": key,
                        "source_path": str(source_path),
                        "source_name": source_path.name,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "destination_md": record["destination_md"],
                        "destination_assets": record["destination_assets"],
                    }
                )
        if summary["sent"] or summary["skipped_active"]:
            try:
                _start_remote_worker(args)
            except Exception as exc:
                summary["errors"] += 1
                warnings.append(f"could not start remote worker: {exc}")
        if records_changed:
            _save_single_records(state_dir, records)
        payload = {
            "schema": "shadowshelf-single-push-v1",
            "generated_at": _now_iso(),
            "cwd": str(cwd),
            "output_dir": str(output_path) if output_path else None,
            "summary": summary,
            "jobs": items,
            "missing": missing,
            "warnings": warnings,
        }
        _record_action_history(
            state_dir,
            "single push",
            summary,
            status="ok" if summary["errors"] == 0 else "error",
            details={
                "cwd": str(cwd),
                "output_dir": str(output_path) if output_path else None,
                "items": [
                    {
                        "attachment_key": it.get("attachment_key"),
                        "source_path": it.get("source_path"),
                        "status": it.get("status"),
                    }
                    for it in items
                ],
            },
        )
        if as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            st = _single_style_fns()
            out_note = f"  output={output_path}" if output_path else "  output=next to source"
            print(
                st["bold"](st["cyan"]("shadowshelf single push"))
                + "  "
                + st["dim"](f"cwd={cwd}{out_note}")
            )
            for it in items:
                state = str(it.get("status") or "")
                if state == "queued":
                    mark = st["green"]("✓")
                elif state.startswith("skipped"):
                    mark = st["yellow"]("○")
                else:
                    mark = st["red"]("✗")
                detail = [
                    mark,
                    st["bold"](str(it.get("attachment_key") or "")),
                    str(it.get("source_name") or ""),
                    st["dim"](f"{it.get('page_count', 0)}p"),
                    state,
                ]
                print("  " + "  ".join(detail))
                if it.get("destination_md"):
                    print("      " + st["dim"]("→ " + str(it.get("destination_md"))))
                if it.get("error"):
                    print("      " + st["red"]("✗ " + str(it.get("error"))))
            for spec in missing:
                print("  " + st["red"]("✗ missing ") + str(spec))
            for warning in warnings:
                print("  " + st["yellow"]("! ") + str(warning))
            print(
                "  "
                + st["bold"](
                    f"sent={summary['sent']} skipped_active={summary['skipped_active']} "
                    f"skipped_done={summary['skipped_done']} missing={summary['missing']} "
                    f"errors={summary['errors']}"
                )
            )
        rc = 0 if summary["errors"] == 0 else 1
        if getattr(args, "watch", False):
            _run_watch_single_status(args)
        return rc
    except Exception as exc:
        summary["errors"] += 1
        payload = {
            "schema": "shadowshelf-single-push-v1",
            "generated_at": _now_iso(),
            "cwd": str(cwd),
            "output_dir": str(output_path) if output_path else None,
            "summary": summary,
            "jobs": items,
            "missing": missing,
            "warnings": warnings,
            "error": f"{type(exc).__name__}: {exc}",
        }
        _record_action_history(
            state_dir,
            "single push",
            summary,
            status="error",
            details={"cwd": str(cwd), "output_dir": str(output_path) if output_path else None},
        )
        if as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            st = _single_style_fns()
            print(st["bold"](st["cyan"]("shadowshelf single push")))
            print("  " + st["red"]("✗ FATAL: " + str(payload["error"])))
        return 1
    finally:
        _release_lock(lock_fh)


def _single_status_payload(args: argparse.Namespace) -> dict:
    _resolve_runtime(args)
    state_dir = Path(args.state_dir).expanduser()
    records = _load_single_records(state_dir)
    remote_error: str | None = None
    remote_status: dict = {}
    try:
        remote_status = _remote_json(
            args, "status", timeout=max(10, min(args.remote_command_timeout, 30))
        )
    except Exception as exc:
        remote_error = f"{type(exc).__name__}: {exc}"
    remote_by_key = {
        str(j.get("attachment_key")): j
        for j in (remote_status.get("jobs") or [])
        if j.get("attachment_key")
    }
    # Include remote-only single jobs if the local record was lost.
    for key, rjob in remote_by_key.items():
        if key in records:
            continue
        if str(rjob.get("kind") or "") == "single" or rjob.get("single"):
            source_path = str(rjob.get("source_path") or "")
            if not source_path:
                continue
            records[key] = {
                "attachment_key": key,
                "source_path": source_path,
                "source_name": rjob.get("source_name")
                or Path(source_path).name,
                "asset_name": rjob.get("asset_name")
                or _single_asset_name(Path(source_path)),
                "md_name": f"{Path(source_path).stem}.md",
                "output_dir": rjob.get("output_dir"),
                "cwd": rjob.get("cwd") or "",
                "status": "queued",
            }
    jobs: list[dict] = []
    for key, record in records.items():
        rjob = remote_by_key.get(key) or {}
        destination = _single_destination(record)
        if rjob:
            state = str(rjob.get("state") or "queued")
            paused = bool(rjob.get("paused"))
            if paused and state == "queued":
                state = "paused"
        elif record.get("pulled_at"):
            state = "pulled"
        else:
            state = str(record.get("final_status") or record.get("status") or "unknown")
        pages_total = int(rjob.get("pages_total") or record.get("page_count") or 0)
        pages_done = int(rjob.get("pages_done") or 0)
        if state == "done" and not pages_done:
            pages_done = pages_total
        if state == "pulled" and not pages_done:
            pages_done = pages_total
        jobs.append(
            {
                "attachment_key": key,
                "source_path": record.get("source_path"),
                "source_name": record.get("source_name")
                or Path(str(record.get("source_path") or "")).name,
                "output_dir": record.get("output_dir"),
                "cwd": record.get("cwd"),
                "destination_md": destination["markdown"],
                "destination_assets": destination["assets"],
                "asset_name": destination["asset_name"],
                "state": state,
                "paused": bool(rjob.get("paused")),
                "priority": rjob.get("priority", record.get("priority")),
                "chunks_done": int(rjob.get("chunks_done") or 0),
                "chunks_total": int(rjob.get("chunks_total") or 0),
                "pages_done": pages_done,
                "pages_total": pages_total,
                "error": rjob.get("error"),
                "queued_at": rjob.get("queued_at") or record.get("queued_at"),
                "pulled_at": record.get("pulled_at"),
            }
        )
    order = {
        "running": 0,
        "paused": 1,
        "queued": 2,
        "error": 3,
        "done": 4,
        "pulled": 5,
    }
    jobs.sort(
        key=lambda j: (
            order.get(str(j.get("state")), 6),
            str(j.get("queued_at") or ""),
            str(j.get("attachment_key") or ""),
        )
    )
    counts = {
        "total": len(jobs),
        "running": sum(1 for j in jobs if j["state"] == "running"),
        "queued": sum(1 for j in jobs if j["state"] in ("queued", "paused")),
        "done": sum(1 for j in jobs if j["state"] == "done"),
        "pulled": sum(1 for j in jobs if j["state"] == "pulled"),
        "error": sum(1 for j in jobs if j["state"] == "error"),
    }
    counts["other"] = max(
        0,
        counts["total"]
        - counts["running"]
        - counts["queued"]
        - counts["done"]
        - counts["pulled"]
        - counts["error"],
    )
    server_time = remote_status.get("generated_at") if remote_error is None else None
    return {
        "schema": "shadowshelf-single-status-v1",
        "generated_at": _now_iso(),
        "server_time": server_time,
        "remote_reachable": remote_error is None,
        "remote_error": remote_error,
        "summary": counts,
        "jobs": jobs,
    }


def _render_single_status_payload(
    args: argparse.Namespace, payload: dict, *, compact_json: bool = False
) -> None:
    as_json = bool(getattr(args, "json", False))
    if as_json:
        if compact_json:
            print(json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)
        else:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    st = _single_style_fns()
    header_parts = [st["dim"](f"local {payload.get('generated_at') or '-'}")]
    header_parts.append(st["dim"](f"server {payload.get('server_time') or '-'}"))
    print(
        st["bold"](st["cyan"]("shadowshelf single status"))
        + "  "
        + "  ".join(header_parts)
    )
    if not payload.get("remote_reachable"):
        print("  " + st["red"]("✗ remote unreachable: ") + str(payload.get("remote_error")))
    counts = payload.get("summary") or {}
    print(
        "  "
        + "  ·  ".join(
            [
                st["cyan"](f"◐ {counts.get('running', 0)} running"),
                st["yellow"](f"○ {counts.get('queued', 0)} queued"),
                st["magenta"](f"⇣ {counts.get('done', 0)} ready to pull"),
                st["green"](f"✓ {counts.get('pulled', 0)} pulled"),
                st["red"](f"✗ {counts.get('error', 0)} errors"),
            ]
        )
    )
    jobs = payload.get("jobs") or []
    if not jobs:
        print("  " + st["dim"]("○ no single-file jobs recorded"))
        return
    for job in jobs:
        print(_render_single_job_line(job, st))
        if job.get("source_path"):
            print("      " + st["dim"]("source " + str(job.get("source_path"))))
    if getattr(args, "watch", False):
        sys.stdout.flush()


def _render_single_status(args: argparse.Namespace, *, compact_json: bool = False) -> None:
    payload = _single_status_payload(args)
    _render_single_status_payload(args, payload, compact_json=compact_json)


def cmd_single_status(args: argparse.Namespace) -> int:
    if getattr(args, "history", None) is not None:
        _resolve_runtime(args)
        _render_action_history(
            Path(args.state_dir).expanduser(),
            as_json=bool(getattr(args, "json", False)),
            limit=int(args.history),
        )
        return 0
    if getattr(args, "watch", False):
        as_json = bool(getattr(args, "json", False))

        def fetch():
            return _single_status_payload(args)

        def render(payload: dict) -> None:
            _render_single_status_payload(args, payload, compact_json=as_json)

        return _watch_loop(args, fetch, render)
    _render_single_status(args)
    return 0


def _run_watch_single_status(args: argparse.Namespace) -> int:
    ns = argparse.Namespace(**vars(args))
    ns.command = "single"
    ns.single_command = "status"
    ns.watch = True
    ns.history = None
    return cmd_single_status(ns)


def _single_assets_conflict(assets_target: Path) -> bool:
    if not assets_target.exists():
        return False
    if assets_target.is_file() or assets_target.is_symlink():
        return True
    try:
        return any(
            p.is_file() or p.is_symlink()
            for p in assets_target.rglob("*")
        )
    except OSError:
        return True


def cmd_single_pull(args: argparse.Namespace) -> int:
    _resolve_runtime(args)
    state_dir = Path(args.state_dir).expanduser()
    as_json = bool(getattr(args, "json", False))
    if getattr(args, "history", None) is not None:
        _render_action_history(
            state_dir,
            as_json=as_json,
            limit=int(args.history),
        )
        return 0
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_fh = _acquire_single_lock(state_dir)
    summary = {
        "pulled": 0,
        "skipped_stale": 0,
        "skipped_conflict": 0,
        "errors": 0,
        "remote_done": 0,
    }
    if lock_fh is None:
        summary["busy"] = 1
        payload = {
            "schema": "shadowshelf-single-pull-v1",
            "generated_at": _now_iso(),
            "summary": summary,
            "jobs": [],
            "error": "another single operation is already running",
        }
        _record_action_history(state_dir, "single pull", summary, status="error")
        if as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(
                "shadowshelf single pull  "
                + _single_style_fns()["red"]("✗ busy")
            )
        return 3
    fetch_dir = state_dir / "single-fetch"
    items: list[dict] = []
    warnings: list[str] = []
    try:
        records = _load_single_records(state_dir)
        records_changed = False
        engine_version = _engine_fingerprint(args)
        _remote_mkdirs(args)
        _upload_remote_scripts(args)
        status = _remote_json(
            args, "status", timeout=max(10, min(args.remote_command_timeout, 30))
        )
        remote_jobs = [
            j for j in (status.get("jobs") or [])
            if str(j.get("state")) == "done"
        ]
        single_done: list[dict] = []
        for rjob in remote_jobs:
            key = str(rjob.get("attachment_key") or "")
            if not (
                key in records
                or str(rjob.get("kind") or "") == "single"
                or rjob.get("single")
                or key.startswith("single-")
            ):
                continue
            if key not in records and rjob.get("source_path"):
                source_path = Path(str(rjob.get("source_path")))
                directly = _single_record_for_source(
                    source_path,
                    output_dir=(
                        Path(str(rjob.get("output_dir")))
                        if rjob.get("output_dir")
                        else None
                    ),
                    cwd=Path(str(rjob.get("cwd") or source_path.parent)),
                    asset_name=str(
                        rjob.get("asset_name") or _single_asset_name(source_path)
                    ),
                )
                directly.update(
                    {
                        "attachment_key": key,
                        "priority": rjob.get("priority"),
                        "engine_version": rjob.get("engine_version"),
                    }
                )
                records[key] = directly
                records_changed = True
            single_done.append(rjob)
        summary["remote_done"] = len(single_done)
        if getattr(args, "limit", None) is not None:
            single_done = single_done[: max(0, int(args.limit))]
        fetch_dir.mkdir(parents=True, exist_ok=True)
        for job in sorted(single_done, key=lambda j: str(j.get("attachment_key"))):
            key = str(job.get("attachment_key") or "")
            item: dict = {
                "attachment_key": key,
                "source_path": None,
                "destination_md": None,
                "destination_assets": None,
                "status": "error",
            }
            try:
                if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
                    raise ValueError(f"invalid remote key {key!r}")
                record = records.get(key)
                if record is None:
                    raise RuntimeError(f"no local single-file record for {key}")
                source_path = Path(str(record.get("source_path") or ""))
                item["source_path"] = str(source_path)
                destination = _single_destination(record)
                item["destination_md"] = destination["markdown"]
                item["destination_assets"] = destination["assets"]
                source_ok = source_path.exists()
                if not source_ok:
                    raise FileNotFoundError(
                        f"original PDF is missing: {source_path}"
                    )
                size, mtime_ns = _source_fingerprint(source_path)
                if (
                    job.get("engine_version") != engine_version
                    or job.get("source_size") != size
                    or job.get("source_mtime_ns") != mtime_ns
                ):
                    try:
                        _remote_ack(args, key, drop=True)
                    except Exception:
                        pass
                    summary["skipped_stale"] += 1
                    item["status"] = "skipped_stale"
                    record["status"] = "stale"
                    record["final_status"] = "stale"
                    records[key] = record
                    records_changed = True
                    items.append(item)
                    continue
                md_target = Path(destination["markdown"])
                assets_target = Path(destination["assets"])
                force = bool(getattr(args, "force", False))
                if not force:
                    conflicts = []
                    if md_target.exists():
                        conflicts.append(str(md_target))
                    if _single_assets_conflict(assets_target):
                        conflicts.append(str(assets_target))
                    if conflicts:
                        summary["skipped_conflict"] += 1
                        item["status"] = "skipped_conflict"
                        item["conflicts"] = conflicts
                        warnings.append(
                            f"{key}: refusing to overwrite {', '.join(conflicts)} (use --force)"
                        )
                        record["status"] = "conflict"
                        record["final_status"] = "conflict"
                        records[key] = record
                        records_changed = True
                        items.append(item)
                        continue
                remote_out = _remote_join(args.remote_root, "out", f"{key}.md")
                local_tmp = fetch_dir / f"{key}.md"
                _run_scp(
                    args,
                    [f"{args.remote_host}:{remote_out}"],
                    str(local_tmp),
                    timeout=600.0,
                )
                body = local_tmp.read_text(encoding="utf-8", errors="replace")
                assets_zip_name = str(job.get("assets_zip") or f"{key}.assets.zip")
                remote_zip = _remote_join(args.remote_root, "out", assets_zip_name)
                local_zip = fetch_dir / f"{key}.assets.zip"
                _run_scp(
                    args,
                    [f"{args.remote_host}:{remote_zip}"],
                    str(local_zip),
                    timeout=600.0,
                )
                extract_dir = fetch_dir / f"{key}.assets"
                shutil.rmtree(extract_dir, ignore_errors=True)
                _extract_assets_zip(local_zip, extract_dir)
                md_target.parent.mkdir(parents=True, exist_ok=True)
                if assets_target.exists() and not assets_target.is_dir():
                    assets_target.unlink()
                _replace_local_asset_dir(assets_target, extract_dir)
                _atomic_write_text(md_target, body)
                record.update(
                    {
                        "status": "pulled",
                        "final_status": "pulled",
                        "pulled_at": _now_iso(),
                        "destination_md": destination["markdown"],
                        "destination_assets": destination["assets"],
                    }
                )
                records[key] = record
                records_changed = True
                try:
                    _remote_ack(args, key, drop=False)
                except Exception as exc:
                    warnings.append(f"fetched {key} but could not ack server: {exc}")
                try:
                    local_tmp.unlink()
                except OSError:
                    pass
                summary["pulled"] += 1
                item["status"] = "pulled"
                items.append(item)
            except Exception as exc:
                summary["errors"] += 1
                item["status"] = "error"
                item["error"] = f"{type(exc).__name__}: {exc}"
                items.append(item)
        shutil.rmtree(fetch_dir, ignore_errors=True)
        if records_changed:
            _save_single_records(state_dir, records)
        payload = {
            "schema": "shadowshelf-single-pull-v1",
            "generated_at": _now_iso(),
            "summary": summary,
            "jobs": items,
            "warnings": warnings,
        }
        _record_action_history(
            state_dir,
            "single pull",
            summary,
            status="ok" if summary["errors"] == 0 else "error",
            details={
                "cwd": str(Path.cwd()),
                "items": [
                    {
                        "attachment_key": it.get("attachment_key"),
                        "source_path": it.get("source_path"),
                        "destination_md": it.get("destination_md"),
                        "status": it.get("status"),
                    }
                    for it in items
                ],
            },
        )
        if as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            st = _single_style_fns()
            print(
                st["bold"](st["cyan"]("shadowshelf single pull"))
                + "  "
                + st["dim"](str(payload.get("generated_at") or ""))
            )
            for it in items:
                state = str(it.get("status") or "")
                if state == "pulled":
                    mark = st["green"]("✓")
                elif state.startswith("skipped"):
                    mark = st["yellow"]("○")
                else:
                    mark = st["red"]("✗")
                print(
                    "  "
                    + "  ".join(
                        [
                            mark,
                            st["bold"](str(it.get("attachment_key") or "")),
                            state,
                        ]
                    )
                )
                if it.get("destination_md"):
                    print("      " + st["dim"]("→ " + str(it.get("destination_md"))))
                if it.get("destination_assets"):
                    print(
                        "      "
                        + st["dim"]("assets " + str(it.get("destination_assets")))
                    )
                if it.get("error"):
                    print("      " + st["red"]("✗ " + str(it.get("error"))))
            for warning in warnings:
                print("  " + st["yellow"]("! ") + str(warning))
            print(
                "  "
                + st["bold"](
                    f"pulled={summary['pulled']} skipped_stale={summary['skipped_stale']} "
                    f"skipped_conflict={summary['skipped_conflict']} "
                    f"errors={summary['errors']} remote_done={summary['remote_done']}"
                )
            )
        return 0 if summary["errors"] == 0 else 1
    except Exception as exc:
        summary["errors"] += 1
        payload = {
            "schema": "shadowshelf-single-pull-v1",
            "generated_at": _now_iso(),
            "summary": summary,
            "jobs": items,
            "warnings": warnings,
            "error": f"{type(exc).__name__}: {exc}",
        }
        _record_action_history(
            state_dir,
            "single pull",
            summary,
            status="error",
            details={"cwd": str(Path.cwd())},
        )
        if as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            st = _single_style_fns()
            print(st["bold"](st["cyan"]("shadowshelf single pull")))
            print("  " + st["red"]("✗ FATAL: " + str(payload["error"])))
        return 1
    finally:
        shutil.rmtree(fetch_dir, ignore_errors=True)
        _release_lock(lock_fh)


def _format_status_perf(perf: dict | None) -> str:
    if not isinstance(perf, dict) or not perf:
        return ""
    parts: list[str] = []
    pages = int(perf.get("pages") or 0)
    elapsed = float(perf.get("elapsed") or 0)
    if elapsed > 0:
        rate = (pages / (elapsed / 60.0)) if pages else 0.0
        parts.append(f"{pages}p in {format_duration(elapsed)} ({rate:.2f} p/min)")
    conv_s = perf.get("convert_seconds")
    post_s = perf.get("postprocess_seconds")
    if conv_s is not None or post_s is not None:
        parts.append(
            f"doc={format_duration(conv_s or 0)} post={format_duration(post_s or 0)}"
        )
    stages = perf.get("stages") or {}
    stage_items = sorted(
        (
            (str(k), float((v or {}).get("total_s") or 0))
            for k, v in stages.items()
            if isinstance(v, dict)
            and k != "pipeline_total"
            and float(v.get("total_s") or 0) > 0
        ),
        key=lambda kv: kv[1],
        reverse=True,
    )
    if stage_items:
        parts.append(
            "stages "
            + " ".join(f"{k}={format_duration(v)}" for k, v in stage_items[:5])
        )
    formula = perf.get("formula") or {}
    formula_n = int(formula.get("formula_elements") or 0)
    code_n = int(formula.get("code_elements") or 0)
    elems = formula_n + code_n
    if elems or formula.get("vlm_batches"):
        seg = f"formula {elems} elem"
        tokens = int(formula.get("vlm_tokens") or 0)
        vsec = float(formula.get("vlm_seconds") or 0)
        if tokens:
            seg += f", {tokens} tok"
        if vsec > 0:
            seg += f" in {format_duration(vsec)}"
            if tokens:
                seg += f" ({tokens / vsec:.1f} tok/s)"
        errors = int(formula.get("vlm_errors") or 0)
        if errors:
            seg += f", err={errors}"
        stops = formula.get("vlm_stop_reasons") or {}
        if stops:
            seg += " stops=" + ",".join(f"{k}:{v}" for k, v in sorted(stops.items()))
        parts.append(seg)
    gpu = perf.get("gpu") or {}
    if gpu:
        try:
            parts.append(
                "vram "
                f"reserved={float(gpu.get('reserved_mb') or 0) / 1024:.2f}GB "
                f"peak={float(gpu.get('peak_reserved_mb') or 0) / 1024:.2f}"
                f"/{float(gpu.get('total_mb') or 0) / 1024:.2f}GB"
            )
        except (TypeError, ValueError):
            pass
    memory = perf.get("memory") or {}
    if memory.get("working_set_mb"):
        parts.append(f"rss={float(memory['working_set_mb']) / 1024:.1f}GB")
    return "; ".join(parts)


def _format_status_chunk(chunk: dict | None, elapsed: float | None) -> str:
    if not isinstance(chunk, dict):
        return ""
    number = chunk.get("number") or (int(chunk.get("index") or 0) + 1)
    total = chunk.get("total")
    first = chunk.get("first")
    last = chunk.get("last")
    text = f"chunk {number}/{total} p{first}-{last}"
    if elapsed is not None:
        text += f" {format_duration(elapsed)}"
    return text


def _status_use_color() -> bool:
    setting = os.environ.get("SHADOWSHELF_COLOR", "auto").strip().lower()
    if setting in ("always", "1", "true", "yes", "on"):
        return True
    if setting in ("never", "0", "false", "no", "off"):
        return False
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def _status_bar(done: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "░" * width
    ratio = max(0.0, min(1.0, float(done) / float(total)))
    filled = int(round(ratio * width))
    if filled == width and done < total:
        filled = width - 1
    elif filled == 0 and done > 0:
        filled = 1
    return "█" * filled + "░" * (width - filled)


def _status_meta_value(value):
    if not value:
        return None
    try:
        return json.loads(value)
    except Exception:
        return value


def _status_simple_data(data: dict, *, remote_only: bool = False) -> dict:
    local = data.get("local") or {}
    remote = data.get("remote") or {}
    reachable = bool(remote.get("reachable"))
    counts = remote.get("counts") or {} if reachable else {}
    chunks = remote.get("chunks") or {} if reachable else {}
    backlog = remote.get("backlog") or {} if reachable else {}
    workers = remote.get("workers") or [] if reachable else []
    local_errors = len(local.get("errors") or [])
    remote_errors = int(counts.get("error") or 0)
    pages_done = int(backlog.get("pages_done") or 0)
    pages_total = int(backlog.get("pages_total") or 0)
    chunks_done = int(chunks.get("done") or 0)
    chunks_total = int(chunks.get("total") or 0)
    if pages_total > 0:
        percent = round(100.0 * pages_done / pages_total, 2)
    elif chunks_total > 0:
        percent = round(100.0 * chunks_done / chunks_total, 2)
    else:
        percent = 100.0 if data.get("ready") else 0.0
    simple: dict = {
        "ready": bool(data.get("ready")),
        "state": data.get("state"),
        "server_time": data.get("server_time"),
    }
    if not remote_only:
        simple.update(
            {
                "local_documents": int((local.get("documents") or {}).get("ok") or 0),
                "local_in_progress": len(local.get("in_progress") or []),
                "local_errors": local_errors,
            }
        )
    simple.update(
        {
            "remote_reachable": reachable,
            "workers_running": len(workers),
            "queued": int(counts.get("queued") or 0),
            "running": int(counts.get("running") or 0),
            "done_awaiting_pull": int(counts.get("done") or 0),
            "errors": local_errors + remote_errors if not remote_only else remote_errors,
            "chunks_done": chunks_done,
            "chunks_total": chunks_total,
            "pages_done": pages_done,
            "pages_total": pages_total,
            "pages_remaining": int(backlog.get("pages_remaining") or 0),
            "progress_percent": percent,
            "pages_per_min": backlog.get("throughput_pages_per_min"),
            "eta_seconds": backlog.get("eta_seconds"),
        }
    )
    if not reachable and remote.get("error"):
        simple["error"] = remote.get("error")
    return simple


def _render_status_simple(data: dict, *, remote_only: bool = False) -> None:
    simple = _status_simple_data(data, remote_only=remote_only)
    for key, value in simple.items():
        if value is None:
            text = "-"
        elif isinstance(value, bool):
            text = "true" if value else "false"
        elif key == "eta_seconds":
            text = f"{value} ({format_duration(value)})"
        else:
            text = str(value)
        print(f"{key}: {text}")


def _status_top_stage(stages: dict | None) -> tuple[str, float] | None:
    if not isinstance(stages, dict):
        return None
    items: list[tuple[str, float]] = []
    for name, value in stages.items():
        if name in ("pipeline_total",):
            continue
        if isinstance(value, dict):
            value = value.get("total_s")
        try:
            seconds = float(value or 0)
        except (TypeError, ValueError):
            continue
        if seconds > 0:
            items.append((str(name), seconds))
    if not items:
        return None
    return max(items, key=lambda kv: kv[1])


def _render_status_human(
    data: dict, *, remote_only: bool = False, performance: bool = False
) -> None:
    color = _status_use_color()

    def c(text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if color else text

    def bold(s: str) -> str:
        return c(s, "1")

    def dim(s: str) -> str:
        return c(s, "90")

    def red(s: str) -> str:
        return c(s, "31")

    def green(s: str) -> str:
        return c(s, "32")

    def yellow(s: str) -> str:
        return c(s, "33")

    def cyan(s: str) -> str:
        return c(s, "36")

    def magenta(s: str) -> str:
        return c(s, "35")

    def row(label: str, value: str) -> None:
        print(f"  {dim(label.ljust(11))} {value}")

    def section(title: str, suffix: str = "") -> None:
        text = bold(title)
        if suffix:
            text += "  " + dim(suffix)
        print(text)

    server_time = data.get("server_time")
    header_parts = [dim(f"local {data.get('generated_at') or '-'}")]
    if server_time:
        header_parts.append(dim(f"server {server_time}"))
    else:
        header_parts.append(dim("server -"))
    print(bold(cyan("shadowshelf status")) + "  " + "  ".join(header_parts))
    state = str(data.get("state") or "unknown")
    state_style = {
        "ready": (green, "✓"),
        "running": (cyan, "◐"),
        "queued": (yellow, "○"),
        "ready_to_pull": (magenta, "⇣"),
        "error": (red, "✗"),
        "offline": (red, "✗"),
        "uninitialized": (yellow, "○"),
    }.get(state, (yellow, "●"))
    style_fn, symbol = state_style
    print(
        f"{dim('state')}    {bold(style_fn(symbol + ' ' + state))}"
        f"  ·  ready={'yes' if data.get('ready') else 'no'}"
    )

    local = data.get("local") or {}
    if not remote_only:
        print()
        section("Local", str(local.get("state_dir") or ""))
        if not local.get("initialized"):
            row("State", yellow("○ not initialized (run `shadowshelf update` or `shadowshelf pull`)"))
        else:
            docs = local.get("documents") or {}
            by_status = docs.get("by_status") or {}
            doc_parts = [green(f"✓ {int(docs.get('ok') or 0)} ok")]
            doc_parts.append(f"{int(docs.get('indexed_pages') or 0)} pages indexed")
            extra_statuses = [
                (str(k), int(v))
                for k, v in sorted(by_status.items())
                if k != "ok" and int(v or 0) > 0
            ]
            for name, count in extra_statuses:
                if name == "error":
                    doc_parts.append(red(f"✗ {count} errors"))
                elif name == "in_progress":
                    doc_parts.append(yellow(f"◐ {count} in progress"))
                else:
                    doc_parts.append(f"{count} {name}")
            row("Documents", "  ·  ".join(doc_parts))
            if local.get("last_finished"):
                row("Finished", str(local.get("last_finished")))
            if local.get("last_pull_finished"):
                row("Pulled", str(local.get("last_pull_finished")))
            if local.get("engine_version"):
                row("Engine", str(local.get("engine_version")))
            for meta_key, label in (
                ("last_summary", "Last update"),
                ("last_push", "Last push"),
                ("last_pull", "Last pull"),
            ):
                meta_val = local.get(meta_key)
                if meta_val is not None:
                    if isinstance(meta_val, (dict, list)):
                        meta_text = json.dumps(meta_val, ensure_ascii=False, sort_keys=True)
                    else:
                        meta_text = str(meta_val)
                    row(label, meta_text)
            active_local = local.get("in_progress") or []
            if active_local:
                row("In progress", yellow(str(len(active_local))))
                for item in active_local[:10]:
                    row(
                        "",
                        f"{item.get('attachment_key')}: "
                        f"{item.get('chunks_done')}/{item.get('chunks_total')} chunks "
                        f"({item.get('output_rel')})",
                    )
            errors_local = local.get("errors") or []
            if errors_local:
                row("Errors", red(str(len(errors_local))))
                for item in errors_local[:10]:
                    err = str(item.get("error") or "").splitlines()
                    row("", red(f"✗ {item.get('attachment_key')}: {err[0] if err else 'error'}"))
                if len(errors_local) > 10:
                    row("", dim(f"… {len(errors_local) - 10} more"))
            cache = local.get("chunk_cache") or {}
            cache_docs = int(cache.get("documents") or 0)
            if cache_docs:
                cache_mb = float(cache.get("bytes") or 0) / (1024 * 1024)
                row("Chunk cache", f"{cache_docs} doc(s), {cache_mb:.1f} MiB {dim('(transient)')}")
            else:
                row("Chunk cache", dim("empty"))
            out_parts = [f"{int(local.get('markdown_files') or 0)} markdown files"]
            if local.get("library_bib_bytes") is not None:
                out_parts.append(
                    f"library.bib {float(local.get('library_bib_bytes') or 0) / 1024:.1f} KiB"
                )
            if local.get("index_tsv_bytes") is not None:
                out_parts.append(
                    f"index.tsv {float(local.get('index_tsv_bytes') or 0) / 1024:.1f} KiB"
                )
            row("Output", "  ·  ".join(out_parts))

    remote = data.get("remote") or {}
    host = (remote.get("config") or {}).get("host") or "remote"
    root = (remote.get("config") or {}).get("root") or ""
    print()
    section("Remote", f"{host}  {root}")
    if not remote.get("reachable"):
        row("Status", red(f"✗ unreachable: {remote.get('error') or 'unknown error'}"))
        return

    gpu = remote.get("gpu")
    if isinstance(gpu, dict):
        gpu_parts: list[str] = []
        if gpu.get("name"):
            gpu_parts.append(bold(str(gpu.get("name"))))
        if gpu.get("memory_total_mb") is not None:
            used = float(gpu.get("memory_used_mb") or 0)
            total_mem = float(gpu.get("memory_total_mb") or 0)
            pct = (100.0 * used / total_mem) if total_mem > 0 else 0.0
            vram_bar = _status_bar(int(round(pct)), 100, 12)
            gpu_parts.append(
                f"VRAM {vram_bar} {used / 1024:.1f}/{total_mem / 1024:.1f} GiB ({pct:.0f}%)"
            )
        if gpu.get("utilization_gpu_pct") is not None:
            gpu_parts.append(cyan(f"compute {float(gpu['utilization_gpu_pct']):.0f}%"))
        if gpu.get("utilization_memory_pct") is not None:
            gpu_parts.append(f"mem {float(gpu['utilization_memory_pct']):.0f}%")
        if gpu.get("temperature_c") is not None:
            gpu_parts.append(f"{float(gpu['temperature_c']):.0f}°C")
        if gpu.get("power_w") is not None:
            gpu_parts.append(f"{float(gpu['power_w']):.0f} W")
        if gpu_parts:
            row("GPU", "  ·  ".join(gpu_parts))
    else:
        row("GPU", dim("unavailable"))

    workers = remote.get("workers") or []
    if workers:
        row("Workers", green(f"● {len(workers)} running"))
        for rw in workers[:12]:
            parts = [bold(f"● pid {rw.get('pid')}"), str(rw.get("state") or "running")]
            if rw.get("priority"):
                parts.append(dim(f"priority={rw.get('priority')}"))
            if rw.get("current_key"):
                parts.append(bold(f"job {rw.get('current_key')}"))
            else:
                parts.append(dim("idle"))
            if rw.get("chunks_total"):
                parts.append(f"chunks {rw.get('chunks_done', 0)}/{rw.get('chunks_total')}")
            if rw.get("pages_total"):
                parts.append(f"pages {rw.get('pages_done', 0)}/{rw.get('pages_total')}")
            if rw.get("pages_per_min"):
                parts.append(f"{float(rw['pages_per_min']):.2f} p/min")
            if rw.get("eta_seconds") is not None:
                parts.append(f"ETA {format_duration(rw.get('eta_seconds'))}")
            chunk_text = _format_status_chunk(
                rw.get("current_chunk"), rw.get("current_chunk_elapsed_seconds")
            )
            if chunk_text:
                parts.append(cyan(chunk_text))
            print("    " + "  ·  ".join(parts))
    else:
        row("Workers", dim("○ 0 running"))

    counts = remote.get("counts") or {}
    queue_parts = [
        yellow(f"○ {int(counts.get('queued') or 0)} queued"),
        cyan(f"◐ {int(counts.get('running') or 0)} running"),
        magenta(f"⇣ {int(counts.get('done') or 0)} ready to pull"),
    ]
    if int(counts.get("error") or 0):
        queue_parts.append(red(f"✗ {int(counts.get('error') or 0)} errors"))
    else:
        queue_parts.append(dim("✓ 0 errors"))
    row("Queue", "  ·  ".join(queue_parts))

    backlog = remote.get("backlog") or {}
    bdone = int(backlog.get("pages_done") or 0)
    btotal = int(backlog.get("pages_total") or 0)
    if btotal > 0:
        bpct = 100.0 * bdone / btotal
        row(
            "Backlog",
            f"{_status_bar(bdone, btotal, 24)} {bdone}/{btotal} pages ({bpct:.1f}%)"
            f"  ·  {int(backlog.get('pages_remaining') or 0)} remaining",
        )
        rate = backlog.get("throughput_pages_per_min")
        eta_parts: list[str] = []
        if rate:
            eta_parts.append(f"{float(rate):.2f} pages/min")
        if backlog.get("eta_seconds") is not None:
            eta_parts.append(f"ETA {bold(format_duration(backlog.get('eta_seconds')))}")
        if eta_parts:
            row("", "  ·  ".join(eta_parts))

    jobs = remote.get("jobs") or []
    active = sorted(
        (j for j in jobs if str(j.get("state")) in ("running", "queued")),
        key=lambda j: (
            0 if str(j.get("state")) == "running" else 1,
            str(j.get("queued_at") or ""),
            str(j.get("attachment_key") or ""),
        ),
    )
    if active:
        print()
        section("Active jobs")
        shown = active[:8]
        for job in shown:
            if job.get("state") == "running":
                chunks_done = int(job.get("chunks_done") or 0)
                chunks_total = int(job.get("chunks_total") or 0)
                detail = [f"{chunks_done}/{chunks_total} chunks"]
                if job.get("pages_total"):
                    pdone = int(job.get("pages_done") or 0)
                    ptotal = int(job.get("pages_total") or 0)
                    pct = 100.0 * pdone / ptotal if ptotal > 0 else 0.0
                    detail.append(
                        f"{_status_bar(pdone, ptotal, 14)} {pdone}/{ptotal} pages ({pct:.1f}%)"
                    )
                if job.get("pages_per_min"):
                    detail.append(f"{float(job['pages_per_min']):.2f} p/min")
                if job.get("eta_seconds") is not None:
                    detail.append(f"ETA {format_duration(job.get('eta_seconds'))}")
                print(
                    f"  {cyan('●')} {bold(str(job.get('attachment_key')))}  "
                    f"{cyan('running')}  " + "  ·  ".join(detail)
                )
                current_text = _format_status_chunk(
                    job.get("current_chunk"), job.get("current_chunk_elapsed_seconds")
                )
                if current_text:
                    print(f"      {dim('current')} {current_text}")
                if job.get("last_chunk"):
                    perf_text = _format_status_perf(job.get("last_chunk"))
                    if perf_text:
                        print(f"      {dim('last')}  {perf_text}")
            else:
                queued_parts = [f"{int(job.get('chunks_total') or 0)} chunks"]
                if job.get("pages_total"):
                    queued_parts.append(f"{int(job.get('pages_total') or 0)} pages")
                print(
                    f"  {yellow('○')} {bold(str(job.get('attachment_key')))}  "
                    f"{yellow('queued')}  " + "  ·  ".join(queued_parts)
                )
        if len(active) > len(shown):
            print(f"  {dim(f'… {len(active) - len(shown)} more')}")

    done_jobs = [j for j in jobs if str(j.get("state")) == "done"]
    if done_jobs:
        keys = ", ".join(str(j.get("attachment_key")) for j in done_jobs[:10])
        if len(done_jobs) > 10:
            keys += f", … (+{len(done_jobs) - 10})"
        row("Ready", magenta(f"⇣ {len(done_jobs)} awaiting pull: {keys}"))

    remote_errors = [j for j in jobs if str(j.get("state")) == "error"]
    if remote_errors:
        row("Errors", red(str(len(remote_errors))))
        for job in remote_errors[:10]:
            err = str(job.get("error") or "").splitlines()
            row("", red(f"✗ {job.get('attachment_key')}: {err[0] if err else 'error'}"))
        if len(remote_errors) > 10:
            row("", dim(f"… {len(remote_errors) - 10} more"))

    if performance:
        perf_data = remote.get("performance") or {}
        records = perf_data.get("records") or []
        total_records = int(perf_data.get("total_records") or len(records))
        print()
        section("Performance history", f"{len(records)} shown / {total_records} recorded")
        if not records:
            row("History", dim("no completed chunks recorded yet"))
        else:
            print(
                "    "
                + dim(
                    f"{'finished':12}  {'job':8}  {'chunk':6}  {'pages':>5}  "
                    f"{'time':>8}  {'rate':>9}  {'top stage':<24}  {'formula':<26}  {'vram peak':>10}"
                )
            )
            for rec in records[-25:]:
                ts = str(rec.get("finished_at") or "")
                if len(ts) >= 19:
                    ts = ts[5:19].replace("T", " ")
                try:
                    seconds = float(rec.get("seconds") or 0)
                    rate = float(rec.get("pages_per_min") or 0)
                except (TypeError, ValueError):
                    seconds = 0.0
                    rate = 0.0
                top = _status_top_stage(rec.get("stages"))
                top_text = f"{top[0]} {format_duration(top[1])}" if top else "-"
                formula = rec.get("formula") or {}
                elems = int(formula.get("elements") or 0)
                tokens = int(formula.get("vlm_tokens") or 0)
                tps = formula.get("tokens_per_s")
                if elems or tokens:
                    formula_text = f"{elems}el {tokens}tok"
                    if tps:
                        formula_text += f" {float(tps):.1f}/s"
                else:
                    formula_text = "-"
                gpu = rec.get("gpu") or {}
                try:
                    peak_mb = float(
                        gpu.get("peak_reserved_mb")
                        or gpu.get("reserved_mb")
                        or 0
                    )
                    total_mb = float(gpu.get("total_mb") or 0)
                    vram_text = (
                        f"{peak_mb / 1024:.1f}/{total_mb / 1024:.1f}G"
                        if total_mb
                        else f"{peak_mb / 1024:.1f}G"
                    )
                except (TypeError, ValueError):
                    vram_text = "-"
                chunk_text = f"{rec.get('chunk')}/{rec.get('chunk_total')}"
                print(
                    "    "
                    f"{ts:12}  {str(rec.get('job') or ''):8}  {chunk_text:6}  "
                    f"{str(rec.get('pages') or 0):>5}  "
                    f"{format_duration(seconds):>8}  {rate:>7.2f}/m  "
                    f"{top_text[:24]:<24}  {formula_text[:26]:<26}  {vram_text:>10}"
                )


def _watch_interval_seconds(args: argparse.Namespace) -> float:
    value = getattr(args, "watch_interval", None)
    if value is None:
        env_val = os.environ.get("SHADOWSHELF_WATCH_INTERVAL")
        try:
            value = float(env_val) if env_val not in (None, "") else 15.0
        except (TypeError, ValueError):
            value = 15.0
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = 15.0
    return max(0.0, seconds)


def _watch_loop(
    args: argparse.Namespace,
    fetch_once,
    render_once=None,
) -> int:
    """Repeatedly fetch fresh data, then replace the displayed output.

    The previous output stays visible while the next query runs; only after
    new data has arrived is the screen cleared and redrawn. A status line
    distinguishes waiting between refreshes from waiting for queried data.
    ``render_once=None`` keeps the legacy two-argument callback form.
    """
    legacy = render_once is None
    legacy_render = fetch_once if legacy else None
    first = True
    as_json = bool(getattr(args, "json", False))
    try:
        tty = bool(sys.stdout.isatty())
    except Exception:
        tty = False
    status_active = False

    def write_status(text: str) -> None:
        nonlocal status_active
        if as_json:
            return
        if tty:
            sys.stdout.write("\r\x1b[K" + text)
            sys.stdout.flush()
            status_active = True
        else:
            print(text, flush=True)

    def clear_status_line() -> None:
        nonlocal status_active
        if tty and status_active:
            sys.stdout.write("\r\x1b[K")
            sys.stdout.flush()
            status_active = False

    def clear_screen() -> None:
        nonlocal status_active
        if tty:
            sys.stdout.write("\x1b[2J\x1b[H")
            sys.stdout.flush()
            status_active = False

    try:
        # Enter the full-screen watch view immediately for human TTY output.
        if tty and not as_json:
            clear_screen()
        while True:
            cycle_start = time.monotonic()
            write_status("  ⟳ waiting for queried data to come in...")
            data = None if legacy else fetch_once()
            # Only replace the old output now that the new data is ready.
            if not as_json:
                if not first:
                    clear_screen()
                else:
                    clear_status_line()
            if legacy:
                legacy_render(first)
            else:
                render_once(data)
            first = False
            interval = _watch_interval_seconds(args)
            elapsed = time.monotonic() - cycle_start
            wait = max(0.0, interval - elapsed)
            if not legacy and not as_json:
                write_status(
                    f"  ○ waiting {wait:.1f}s until next refresh (Ctrl-C to stop)"
                )
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        if not as_json:
            if tty and status_active:
                try:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                except Exception:
                    pass
            else:
                try:
                    print()
                except Exception:
                    pass
        return 0


def _status_namespace_from(args: argparse.Namespace) -> argparse.Namespace:
    ns = argparse.Namespace(**vars(args))
    ns.command = "status"
    ns.simple = False
    ns.remote = False
    ns.performance = False
    ns.watch = True
    ns.history = None
    return ns


def _run_watch_status(args: argparse.Namespace) -> int:
    return cmd_status(_status_namespace_from(args))


def _collect_status_data(args: argparse.Namespace) -> dict:
    _resolve_runtime(args)
    state_dir = Path(args.state_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    db_path = state_dir / "state.sqlite"
    local: dict = {
        "initialized": db_path.exists(),
        "config_path": args.config_path or None,
        "state_dir": str(state_dir),
        "output_dir": str(output_dir),
        "engine_version": None,
        "last_finished": None,
        "last_pull_finished": None,
        "last_summary": None,
        "last_push": None,
        "last_pull": None,
        "documents": {"by_status": {}, "ok": 0, "indexed_pages": 0},
        "in_progress": [],
        "errors": [],
        "chunk_cache": {"documents": 0, "bytes": 0},
        "markdown_files": 0,
        "library_bib_bytes": None,
        "index_tsv_bytes": None,
    }
    if db_path.exists():
        con = sqlite3.connect(str(db_path))
        con.row_factory = sqlite3.Row
        try:
            meta = {r["key"]: r["value"] for r in con.execute("SELECT key,value FROM meta")}
            local["engine_version"] = meta.get("engine_version")
            local["last_finished"] = meta.get("last_finished")
            local["last_pull_finished"] = meta.get("last_pull_finished")
            for key in ("last_summary", "last_push", "last_pull"):
                local[key] = _status_meta_value(meta.get(key))
            by_status = {
                str(row["status"]): int(row["n"])
                for row in con.execute(
                    "SELECT status, COUNT(*) AS n FROM docs GROUP BY status ORDER BY status"
                ).fetchall()
            }
            total_pages = con.execute(
                "SELECT COALESCE(SUM(page_count),0) FROM docs WHERE status='ok'"
            ).fetchone()[0]
            local["documents"] = {
                "by_status": by_status,
                "ok": by_status.get("ok", 0),
                "indexed_pages": int(total_pages or 0),
            }
            local["in_progress"] = [
                {
                    "attachment_key": row["attachment_key"],
                    "output_rel": row["output_rel"],
                    "chunks_done": row["chunks_done"],
                    "chunks_total": row["chunks_total"],
                }
                for row in con.execute(
                    "SELECT attachment_key, output_rel, chunks_done, chunks_total "
                    "FROM docs WHERE status='in_progress' ORDER BY updated_at DESC LIMIT 10"
                ).fetchall()
            ]
            local["errors"] = [
                {
                    "attachment_key": row["attachment_key"],
                    "error": row["error"],
                }
                for row in con.execute(
                    "SELECT attachment_key, error FROM docs WHERE status='error' "
                    "ORDER BY attachment_key"
                ).fetchall()
            ]
        finally:
            con.close()
    chunk_dir = state_dir / "chunks"
    if chunk_dir.exists():
        chunk_dirs = [d for d in chunk_dir.iterdir() if d.is_dir()]
        chunk_bytes = sum(
            p.stat().st_size for d in chunk_dirs for p in d.glob("*") if p.is_file()
        )
        local["chunk_cache"] = {
            "documents": len(chunk_dirs),
            "bytes": chunk_bytes,
        }
    out_sub = output_dir / args.output_subdir
    md_files = list(out_sub.glob("*.md")) if out_sub.exists() else []
    local["markdown_files"] = len(md_files)
    bib = output_dir / "library.bib"
    if bib.exists():
        local["library_bib_bytes"] = bib.stat().st_size
    idx = output_dir / "index.tsv"
    if idx.exists():
        local["index_tsv_bytes"] = idx.stat().st_size

    remote_status = _remote_status_call(
        args, performance=bool(getattr(args, "performance", False))
    )
    remote = dict(remote_status)
    remote["config"] = {
        "host": args.remote_host,
        "root": args.remote_root,
        "python": args.remote_python,
        "workers": args.remote_workers,
        "priority": args.remote_priority,
        "device": args.remote_device,
    }
    remote["reachable"] = "error" not in remote_status

    local_errors = len(local["errors"])
    local_active = len(local["in_progress"])
    if remote["reachable"]:
        rcounts = remote.get("counts") or {}
        rqueued = int(rcounts.get("queued") or 0)
        rrunning = int(rcounts.get("running") or 0)
        rdone = int(rcounts.get("done") or 0)
        rerrors = int(rcounts.get("error") or 0)
    else:
        rqueued = rrunning = rdone = rerrors = 0
    if local_errors or (remote["reachable"] and rerrors):
        state = "error"
    elif local_active or (remote["reachable"] and rrunning):
        state = "running"
    elif remote["reachable"] and rqueued:
        state = "queued"
    elif remote["reachable"] and rdone:
        state = "ready_to_pull"
    elif not remote["reachable"]:
        state = "offline"
    elif not local["initialized"]:
        state = "uninitialized"
    else:
        state = "ready"
    server_time = remote.get("generated_at") if remote.get("reachable") else None
    return {
        "schema": "shadowshelf-status-v1",
        "generated_at": _now_iso(),
        "server_time": server_time,
        "ready": state == "ready",
        "state": state,
        "local": local,
        "remote": remote,
    }


def _render_status_data(
    args: argparse.Namespace, data: dict, *, compact_json: bool = False
) -> None:
    remote_only = bool(getattr(args, "remote", False))
    as_json = bool(getattr(args, "json", False))
    simple = bool(getattr(args, "simple", False))
    performance = bool(getattr(args, "performance", False))
    if simple:
        if as_json:
            payload = _status_simple_data(data, remote_only=remote_only)
            if compact_json:
                print(json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)
            else:
                print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            _render_status_simple(data, remote_only=remote_only)
        return
    if as_json:
        if remote_only:
            payload = {
                "schema": data["schema"],
                "generated_at": data["generated_at"],
                "server_time": data.get("server_time"),
                "ready": data["ready"],
                "state": data["state"],
                "remote": data["remote"],
            }
        else:
            payload = data
        if compact_json:
            print(json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)
        else:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    _render_status_human(data, remote_only=remote_only, performance=performance)
    if getattr(args, "watch", False):
        sys.stdout.flush()


def _render_status_once(args: argparse.Namespace, *, compact_json: bool = False) -> None:
    data = _collect_status_data(args)
    _render_status_data(args, data, compact_json=compact_json)


def cmd_status(args: argparse.Namespace) -> int:
    if getattr(args, "history", None) is not None:
        _resolve_runtime(args)
        _render_action_history(
            Path(args.state_dir).expanduser(),
            as_json=bool(getattr(args, "json", False)),
            limit=int(args.history),
        )
        return 0
    if getattr(args, "watch", False):
        as_json = bool(getattr(args, "json", False))

        def fetch():
            return _collect_status_data(args)

        def render(data: dict) -> None:
            _render_status_data(args, data, compact_json=as_json)

        return _watch_loop(args, fetch, render)
    _render_status_once(args)
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    _resolve_runtime(args)
    zotero_dir = Path(args.zotero_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    state_dir = Path(args.state_dir).expanduser()
    ok = True
    print(f"config:      {args.config_path or '(defaults)'}")
    print(f"zotero_dir:  {zotero_dir} ({'ok' if (zotero_dir / 'zotero.sqlite').exists() else 'MISSING zotero.sqlite'})")
    print(f"output_dir:  {output_dir} ({'ok' if output_dir.exists() else 'absent'})")
    print(f"state_dir:   {state_dir} ({'ok' if state_dir.exists() else 'absent'})")
    try:
        import docling

        try:
            from importlib.metadata import version as _pkg_version

            dver = _pkg_version("docling")
        except Exception:
            dver = getattr(docling, "__version__", "?")
        print(f"docling:     {dver}")
    except Exception as exc:
        ok = False
        print(f"docling:     MISSING ({exc})")
    try:
        import pypdfium2

        print(f"pypdfium2:   {getattr(pypdfium2, '__version__', '?')}")
    except Exception as exc:
        ok = False
        print(f"pypdfium2:   MISSING ({exc})")
    tpath = shutil.which("tesseract")
    print(f"tesseract:   {tpath or 'MISSING'}")
    if tpath:
        try:
            proc = subprocess.run(
                ["tesseract", "--list-langs"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=15,
                check=False,
            )
            langs = set(proc.stdout.split())
        except Exception:
            langs = set()
        missing_langs = {"eng", "deu"} - langs
        if missing_langs:
            print(f"tesseract langs: missing {', '.join(sorted(missing_langs))}")
        else:
            print("tesseract langs: eng, deu, osd")
    else:
        ok = False
    local_dir = Path(__file__).resolve().parent
    for fname in ("shadowshelf_docling_worker.py", "shadowshelf_remote.py"):
        path = local_dir / fname
        print(f"{fname}: {'ok' if path.exists() else 'MISSING'}")
        if not path.exists():
            ok = False
    print(f"pipeline:    {PIPELINE_VERSION} ({ENGINE_NAME})")
    print(
        f"remote:      {args.remote_host} root={args.remote_root} "
        f"python={args.remote_python} workers={args.remote_workers} "
        f"priority={args.remote_priority}"
    )
    return 0 if ok else 1


class _StyledHelpParser(argparse.ArgumentParser):
    def format_help(self) -> str:
        return _render_help_human(self)

    def print_help(self, file=None) -> None:
        if file is None:
            file = sys.stdout
        self._print_message(self.format_help(), file)


def _add_help_subparser(
    parent: argparse.ArgumentParser,
    sub_action: argparse._SubParsersAction,
    name: str,
    help_text: str,
    **kwargs,
) -> argparse.ArgumentParser:
    child = sub_action.add_parser(
        name,
        help=help_text,
        description=help_text,
        **kwargs,
    )
    child._shadowshelf_path = list(
        getattr(parent, "_shadowshelf_path", [])
    ) + [name]
    return child


def _subparsers_action(
    parser: argparse.ArgumentParser,
) -> argparse._SubParsersAction | None:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return None


def _subcommand_help_texts(
    sub_action: argparse._SubParsersAction,
) -> dict[str, str]:
    texts: dict[str, str] = {}
    for entry in getattr(sub_action, "_choices_actions", []) or []:
        name = getattr(entry, "dest", None) or getattr(entry, "metavar", None)
        if name:
            texts[str(name)] = str(getattr(entry, "help", "") or "")
    return texts


def _ordered_option_flags(action: argparse.Action) -> list[str]:
    flags = list(action.option_strings)
    short = [f for f in flags if not f.startswith("--")]
    long = [f for f in flags if f.startswith("--")]
    return short + long


def _action_takes_value(action: argparse.Action) -> bool:
    if isinstance(action, (argparse._HelpAction, argparse._VersionAction)):
        return False
    return action.nargs != 0


def _usage_lines(parser: argparse.ArgumentParser) -> list[str]:
    raw_lines = parser.format_usage().rstrip("\n").splitlines()
    if not raw_lines:
        return []
    prefix = "usage: "
    if raw_lines[0].startswith(prefix):
        raw_lines[0] = raw_lines[0][len(prefix) :]
        trimmed = []
        for line in raw_lines[1:]:
            if line.startswith(" " * len(prefix)):
                trimmed.append(line[len(prefix) :])
            else:
                trimmed.append(line.lstrip())
        raw_lines[1:] = trimmed
    return raw_lines


def _plain_usage(parser: argparse.ArgumentParser) -> str:
    return " ".join(line.strip() for line in _usage_lines(parser))


def _json_safe_default(value):
    if value is argparse.SUPPRESS:
        return None
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def _action_help_dict(action: argparse.Action) -> dict:
    flags = _ordered_option_flags(action) if action.option_strings else []
    choices = None
    if action.choices is not None and not isinstance(action.choices, dict):
        try:
            choices = [str(choice) for choice in action.choices]
        except TypeError:
            choices = None
    help_text = (
        ""
        if action.help in (None, argparse.SUPPRESS)
        else str(action.help)
    )
    nargs = action.nargs
    return {
        "name": action.dest,
        "kind": "option" if action.option_strings else "positional",
        "flags": flags,
        "help": help_text,
        "required": bool(action.required),
        "takes_value": _action_takes_value(action),
        "nargs": nargs,
        "metavar": action.metavar if isinstance(action.metavar, str) else None,
        "choices": choices,
        "default": _json_safe_default(action.default),
        "repeatable": isinstance(action, argparse._AppendAction)
        or action.nargs in ("+", "*"),
    }


def _help_parser_details(
    parser: argparse.ArgumentParser,
    path: list[str] | None = None,
) -> dict:
    path = list(path or [])
    options: list[dict] = []
    arguments: list[dict] = []
    subcommands: list[dict] = []
    sub_action = _subparsers_action(parser)
    if sub_action is not None:
        texts = _subcommand_help_texts(sub_action)
        for name, sub in (sub_action.choices or {}).items():
            description = str(sub.description or texts.get(name) or "")
            subcommands.append(
                {
                    "name": name,
                    "command": str(sub.prog),
                    "description": description,
                    "usage": _plain_usage(sub),
                    "arguments": [
                        _action_help_dict(a)
                        for a in sub._actions
                        if not a.option_strings
                        and not isinstance(a, argparse._SubParsersAction)
                        and a.help is not argparse.SUPPRESS
                    ],
                    "options": [
                        _action_help_dict(a)
                        for a in sub._actions
                        if a.option_strings
                        and a.help is not argparse.SUPPRESS
                    ],
                    "subcommands": _nested_subcommand_summaries(sub, path + [name]),
                }
            )
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            continue
        if action.help is argparse.SUPPRESS:
            continue
        item = _action_help_dict(action)
        if action.option_strings:
            options.append(item)
        else:
            arguments.append(item)
    return {
        "description": str(parser.description or ""),
        "usage": _plain_usage(parser),
        "arguments": arguments,
        "options": options,
        "subcommands": subcommands,
    }


def _nested_subcommand_summaries(
    parser: argparse.ArgumentParser,
    path: list[str],
) -> list[dict]:
    sub_action = _subparsers_action(parser)
    if sub_action is None:
        return []
    texts = _subcommand_help_texts(sub_action)
    result: list[dict] = []
    for name, sub in (sub_action.choices or {}).items():
        result.append(
            {
                "name": name,
                "command": str(sub.prog),
                "description": str(sub.description or texts.get(name) or ""),
                "usage": _plain_usage(sub),
                "arguments": [
                    _action_help_dict(a)
                    for a in sub._actions
                    if not a.option_strings
                    and not isinstance(a, argparse._SubParsersAction)
                    and a.help is not argparse.SUPPRESS
                ],
                "options": [
                    _action_help_dict(a)
                    for a in sub._actions
                    if a.option_strings and a.help is not argparse.SUPPRESS
                ],
                "subcommands": _nested_subcommand_summaries(sub, path + [name]),
            }
        )
    return result


def _help_payload(
    parser: argparse.ArgumentParser,
    path: list[str] | None = None,
) -> dict:
    resolved_path = list(path or getattr(parser, "_shadowshelf_path", []) or [])
    details = _help_parser_details(parser, resolved_path)
    return {
        "schema": "shadowshelf-help-v1",
        "command": str(parser.prog),
        "path": resolved_path,
        **details,
    }


def _action_display_label(action: argparse.Action) -> str:
    if action.option_strings:
        label = ", ".join(_ordered_option_flags(action))
        if _action_takes_value(action):
            meta = action.metavar
            if not isinstance(meta, str):
                meta = action.dest.upper() if action.dest else "VALUE"
            if action.nargs == "?":
                part = f"[{meta}]"
            elif action.nargs in ("*", "+"):
                part = f"[{meta} ...]"
            else:
                part = meta
            label += " " + part
        return label
    name = action.metavar if isinstance(action.metavar, str) else str(action.dest)
    if action.nargs in ("*", "+"):
        name += " ..."
    elif action.nargs == "?":
        name = f"[{name}]"
    return name


def _wrap_help_text(text: str, width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in str(text).splitlines() or [""]:
        wrapped = textwrap.wrap(paragraph, width=max(10, width)) or [""]
        lines.extend(wrapped)
    return lines


def _append_help_rows(
    lines: list[str],
    rows: list[tuple[str, str, str]],
    width: int,
    *,
    indent: int = 2,
    max_label: int = 34,
) -> None:
    if not rows:
        return
    label_width = min(max((len(plain) for plain, _, _ in rows), default=0), max_label)
    desc_col = indent + label_width + 2
    desc_width = max(24, width - desc_col)
    for plain, styled, text in rows:
        if len(plain) <= label_width:
            wrapped = _wrap_help_text(text, desc_width) if text else [""]
            first = " " * indent + styled
            if wrapped[0]:
                first += " " * (label_width - len(plain) + 2) + wrapped[0]
            lines.append(first.rstrip())
            for continuation in wrapped[1:]:
                if continuation:
                    lines.append((" " * desc_col + continuation).rstrip())
        else:
            wrapped = _wrap_help_text(text, max(24, width - indent - 4)) if text else [""]
            lines.append(" " * indent + styled)
            for continuation in wrapped:
                if continuation:
                    lines.append((" " * (indent + 4) + continuation).rstrip())


def _render_help_human(parser: argparse.ArgumentParser) -> str:
    st = _style_fns()
    width = max(60, min(shutil.get_terminal_size((100, 24)).columns, 120))
    path = list(getattr(parser, "_shadowshelf_path", []) or [])
    lines: list[str] = []
    title = st["bold"](st["cyan"]("shadowshelf help"))
    if path:
        title += "  " + st["bold"](" ".join(path))
    lines.append(title)
    description = str(parser.description or "").strip()
    if description:
        for desc_line in _wrap_help_text(description, max(24, width - 2)):
            lines.append("  " + desc_line)

    def heading(label: str) -> str:
        return st["bold"](st["cyan"](f"▸ {label}"))

    lines.append("")
    lines.append(heading("Usage"))
    for usage_line in _usage_lines(parser):
        lines.append(("  " + usage_line).rstrip())

    sub_action = _subparsers_action(parser)
    if sub_action is not None:
        texts = _subcommand_help_texts(sub_action)
        rows: list[tuple[str, str, str]] = []
        for name, sub in (sub_action.choices or {}).items():
            text = texts.get(name) or str(sub.description or "")
            nested = _subparsers_action(sub)
            if nested is not None:
                nested_names = ", ".join((nested.choices or {}).keys())
                if nested_names:
                    text = f"{text} — {nested_names}" if text else nested_names
            plain = f"● {name}"
            styled = f"{st['cyan']('●')} {st['bold'](name)}"
            rows.append((plain, styled, text))
        lines.append("")
        lines.append(heading("Commands"))
        _append_help_rows(lines, rows, width)

    argument_rows: list[tuple[str, str, str]] = []
    option_rows: list[tuple[str, str, str]] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            continue
        if action.help is argparse.SUPPRESS:
            continue
        label = _action_display_label(action)
        text = "" if action.help in (None, argparse.SUPPRESS) else str(action.help)
        if action.option_strings:
            option_rows.append((label, st["cyan"](label), text))
        else:
            plain = f"● {label}"
            styled = f"{st['yellow']('●')} {st['bold'](label)}"
            argument_rows.append((plain, styled, text))
    if argument_rows:
        lines.append("")
        lines.append(heading("Arguments"))
        _append_help_rows(lines, argument_rows, width)
    if option_rows:
        lines.append("")
        lines.append(heading("Options"))
        _append_help_rows(lines, option_rows, width)

    lines.append("")
    lines.append(
        "  "
        + st["dim"](
            "Tip: add --json (e.g. `shadowshelf help --json`) for machine-readable help."
        )
    )
    return "\n".join(lines) + "\n"


def _scan_help_target(
    parser: argparse.ArgumentParser,
    tokens: list[str],
) -> tuple[argparse.ArgumentParser, list[str]]:
    target = parser
    path: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            break
        if token in ("-h", "--help", "--json"):
            index += 1
            continue
        if token.startswith("-") and token != "-":
            flag = token.split("=", 1)[0]
            action = None
            for candidate in target._actions:
                if flag in candidate.option_strings:
                    action = candidate
                    break
            if (
                action is not None
                and "=" not in token
                and _action_takes_value(action)
                and index + 1 < len(tokens)
            ):
                next_token = tokens[index + 1]
                if action.nargs == "?":
                    if not next_token.startswith("-"):
                        index += 1
                else:
                    index += 1
            index += 1
            continue
        sub_action = _subparsers_action(target)
        if sub_action is not None:
            choices = sub_action.choices or {}
            if token in choices:
                target = choices[token]
                path.append(token)
                index += 1
                continue
            raise ValueError(f"unknown command: {token}")
        index += 1
    return target, path


def _extract_help_invocation(
    argv: list[str] | None,
) -> tuple[list[str], bool] | None:
    tokens = list(sys.argv[1:] if argv is None else argv)
    help_flag = False
    for token in tokens:
        if token == "--":
            break
        if token in ("-h", "--help"):
            help_flag = True
            break
    help_command = bool(tokens) and tokens[0] == "help"
    if not (help_flag or help_command):
        return None
    scan = tokens[1:] if help_command else tokens
    json_requested = False
    for token in scan:
        if token == "--":
            break
        if token == "--json":
            json_requested = True
            break
    return scan, json_requested


def cmd_help(args: argparse.Namespace) -> int:
    parser = build_parser()
    topic = list(getattr(args, "topic", None) or [])
    try:
        target, path = _scan_help_target(parser, topic)
    except ValueError as exc:
        print(f"shadowshelf: {exc}", file=sys.stderr)
        return 2
    if getattr(args, "json", False):
        print(
            json.dumps(
                _help_payload(target, path),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
    else:
        target.print_help()
    return 0


def _add_path_args(parser: argparse.ArgumentParser, *, zotero: bool = True) -> None:
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config path (default: ~/.config/shadowshelf/config.yml)",
    )
    if zotero:
        parser.add_argument(
            "--zotero-dir",
            default=None,
            help="Zotero data directory (default from config)",
        )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="output mirror directory (default from config)",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="state directory (default from config)",
    )


def _add_watch_history_args(
    parser: argparse.ArgumentParser, *, add_json: bool = True
) -> None:
    parser.add_argument(
        "--watch",
        "-w",
        action="store_true",
        help="keep refreshing status at regular intervals (Ctrl-C to stop)",
    )
    parser.add_argument(
        "--watch-interval",
        type=float,
        default=None,
        help="seconds between watch refreshes (default: config watch.interval or 15)",
    )
    if add_json:
        parser.add_argument(
            "--json",
            action="store_true",
            help="emit machine-readable JSON",
        )
    parser.add_argument(
        "--history",
        nargs="?",
        const=20,
        default=None,
        type=int,
        metavar="N",
        help="show invocation history (optionally the N most recent entries)",
    )


def _add_log_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="show verbose progress output",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress non-error output",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _StyledHelpParser(
        prog="shadowshelf",
        description="Differential Markdown mirror of local document libraries.",
    )
    parser._shadowshelf_path = []
    sub = parser.add_subparsers(dest="command", required=True)

    up = _add_help_subparser(
        parser,
        sub,
        "update",
        "update the mirror locally with Docling (differential)",
    )
    _add_path_args(up)
    up.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="parallel persistent Docling worker subprocesses (default from config: 2)",
    )
    up.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads per Docling worker (default from config: 4)",
    )
    up.add_argument(
        "--chunk-pages",
        type=int,
        default=None,
        help="pages per resumable conversion chunk (default from config: 20)",
    )
    up.add_argument(
        "--formula-max-tokens",
        type=int,
        default=None,
        help="max CodeFormulaV2 tokens per formula (default config: 512)",
    )
    up.add_argument("--ocr-lang", default=None, help="Tesseract OCR languages (default: eng+deu)")
    up.add_argument("--force", action="store_true", help="re-extract everything")
    up.add_argument("--limit", type=int, default=None, help="limit extraction jobs (testing)")
    up.add_argument(
        "--only",
        action="append",
        default=[],
        help="only update matching citekey/attachment key/file (repeatable; testing)",
    )
    up.add_argument("--no-ocr", action="store_true", default=None, help="disable Tesseract OCR")
    up.add_argument(
        "--no-formula",
        action="store_true",
        default=None,
        help="disable CodeFormulaV2 formula enrichment (testing/debugging)",
    )
    up.add_argument(
        "--no-images",
        action="store_true",
        default=None,
        help="disable figure extraction/assets",
    )
    up.add_argument(
        "--no-image-ocr",
        action="store_true",
        default=None,
        help="extract figure PNGs without Tesseract OCR sidecars",
    )
    _add_log_args(up)
    up.set_defaults(func=cmd_update)

    st = _add_help_subparser(
        parser,
        sub,
        "status",
        "show local mirror and remote server status",
    )
    _add_path_args(st, zotero=False)
    st.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON",
    )
    st.add_argument(
        "--simple",
        action="store_true",
        help="show minimal grep-friendly status (combine with --json for minimal JSON)",
    )
    st.add_argument(
        "--remote",
        action="store_true",
        help="show only the remote conversion section",
    )
    st.add_argument(
        "--performance",
        action="store_true",
        help="include remote per-chunk performance history (implies remote query with --performance)",
    )
    _add_watch_history_args(st, add_json=False)
    st.set_defaults(func=cmd_status)

    doc = _add_help_subparser(
        parser,
        sub,
        "doctor",
        "check local dependencies and paths",
    )
    _add_path_args(doc)
    doc.set_defaults(func=cmd_doctor)

    pu = _add_help_subparser(
        parser,
        sub,
        "push",
        "upload PDFs needing conversion and start remote GPU conversion",
    )
    _add_path_args(pu)
    pu.add_argument("--force", action="store_true", help="push even if locally up to date")
    pu.add_argument("--limit", type=int, default=None, help="limit uploads (testing)")
    pu.add_argument(
        "--only",
        action="append",
        default=[],
        help="only push matching citekey/attachment key/file (repeatable)",
    )
    pu.add_argument(
        "--no-images",
        action="store_true",
        default=None,
        help="disable figure extraction/assets",
    )
    pu.add_argument(
        "--no-image-ocr",
        action="store_true",
        default=None,
        help="extract figure PNGs without Tesseract OCR sidecars",
    )
    _add_watch_history_args(pu)
    _add_log_args(pu)
    pu.set_defaults(func=cmd_push)

    pl = _add_help_subparser(
        parser,
        sub,
        "pull",
        "fetch completed remote conversions into the local mirror",
    )
    _add_path_args(pl)
    pl.add_argument("--limit", type=int, default=None, help="limit pulled conversions (testing)")
    pl.add_argument(
        "--only",
        action="append",
        default=[],
        help="only pull matching citekey/attachment key/file (repeatable)",
    )
    pl.add_argument(
        "--no-images",
        action="store_true",
        default=None,
        help="disable figure extraction/assets",
    )
    pl.add_argument(
        "--no-image-ocr",
        action="store_true",
        default=None,
        help="extract figure PNGs without Tesseract OCR sidecars",
    )
    _add_watch_history_args(pl)
    _add_log_args(pl)
    pl.set_defaults(func=cmd_pull)

    single = _add_help_subparser(
        parser,
        sub,
        "single",
        "convert specific PDF files using the same remote conversion pipeline",
    )
    ssub = single.add_subparsers(dest="single_command", required=True)

    sp = _add_help_subparser(
        single,
        ssub,
        "push",
        "enqueue specific PDF files for remote conversion",
    )
    _add_path_args(sp, zotero=False)
    sp.add_argument(
        "files",
        nargs="*",
        help="PDF files, folders or globs (default: *.pdf in the current directory)",
    )
    sp.add_argument(
        "--output",
        default=None,
        help="destination folder for converted markdown/assets (default: next to source PDF)",
    )
    _add_watch_history_args(sp)
    _add_log_args(sp)
    sp.set_defaults(func=cmd_single_push)

    ss = _add_help_subparser(
        single,
        ssub,
        "status",
        "show progress of single-file conversions",
    )
    _add_path_args(ss, zotero=False)
    _add_watch_history_args(ss)
    ss.set_defaults(func=cmd_single_status)

    sl = _add_help_subparser(
        single,
        ssub,
        "pull",
        "fetch completed single-file conversions",
    )
    _add_path_args(sl, zotero=False)
    sl.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing markdown/assets instead of refusing",
    )
    sl.add_argument(
        "--limit",
        type=int,
        default=None,
        help="limit pulled conversions (testing)",
    )
    _add_watch_history_args(sl)
    _add_log_args(sl)
    sl.set_defaults(func=cmd_single_pull)

    hp = _add_help_subparser(
        parser,
        sub,
        "help",
        "show help for a command (use --json for machine-readable output)",
    )
    hp.add_argument(
        "topic",
        nargs="*",
        metavar="command",
        help="command path, for example: single push",
    )
    hp.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON help",
    )
    hp.set_defaults(func=cmd_help)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    help_request = _extract_help_invocation(argv)
    if help_request is not None:
        tokens, as_json = help_request
        try:
            target, path = _scan_help_target(parser, tokens)
        except ValueError as exc:
            print(f"shadowshelf: {exc}", file=sys.stderr)
            return 2
        if as_json:
            print(
                json.dumps(
                    _help_payload(target, path),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            target.print_help()
        return 0
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
