#!/usr/bin/env python3
"""Remote queue/worker controller for shadowshelf conversion on Windows.

This file is uploaded by ``shadowshelf push`` next to
``shadowshelf_docling_worker.py`` and run with the remote server's GPU-enabled
Python interpreter.  It keeps all temporary conversion artefacts inside the
configured remote root directory (incoming/, jobs/, out/, logs/, tmp/,
workers/, locks/).

Subcommands:
  worker --root DIR              process queued jobs (started detached by push)
  start  --root DIR --workers N  ensure N detached workers are running
  status --root DIR              print JSON status of workers and all jobs
  ack    --root DIR --key KEY    remove a completed output after local pull
  drop   --root DIR --key KEY    remove all remote traces of a job
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

import shadowshelf_docling_worker as dw

_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_DEFAULT_PRIORITY = 10
_DEFAULT_SINGLE_PRIORITY = 100
# GPU telemetry is only supplementary status information. Sampling it with
# nvidia-smi can take seconds on a busy Windows GPU, so cache it briefly and
# serve the last known sample if the command times out.
_GPU_CACHE_TTL_SECONDS = 10.0
_GPU_COMMAND_TIMEOUT_SECONDS = 2.0


def _manifest_priority(manifest: dict) -> int:
    try:
        return int(manifest.get("priority") or _DEFAULT_PRIORITY)
    except (TypeError, ValueError):
        return _DEFAULT_PRIORITY


def _manifest_kind(manifest: dict) -> str:
    kind = manifest.get("kind")
    if kind:
        return str(kind)
    return "single" if manifest.get("single") else "zotero"


def _manifest_status_fields(manifest: dict) -> dict:
    """Queue metadata surfaced by status and preserved through job states."""
    fields = {
        "priority": _manifest_priority(manifest),
        "kind": _manifest_kind(manifest),
    }
    for name in (
        "source_name",
        "source_path",
        "output_dir",
        "cwd",
        "citekey",
        "asset_name",
    ):
        value = manifest.get(name)
        if value is not None:
            fields[name] = value
    if manifest.get("single") is not None:
        fields["single"] = bool(manifest.get("single"))
    return fields


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _elapsed_since(iso: str | None, now: _dt.datetime | None = None) -> float | None:
    if not iso:
        return None
    try:
        dt = _dt.datetime.fromisoformat(str(iso))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_dt.timezone.utc)
        current = now or _dt.datetime.now(_dt.timezone.utc)
        return round(max(0.0, (current - dt).total_seconds()), 1)
    except Exception:
        return None


def _optional_float(value) -> float | None:
    try:
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.upper() in ("N/A", "[N/A]", "NOT SUPPORTED"):
            return None
        return float(text)
    except (TypeError, ValueError):
        return None


def _gpu_status(root: Path | None = None) -> dict | None:
    """Query nvidia-smi for live GPU memory/utilisation telemetry.

    When ``root`` is given the result is cached under logs/gpu-status.json for
    a short TTL and reused as a fallback if nvidia-smi is slow/unavailable.
    """
    cache_path = (root / "logs" / "gpu-status.json") if root is not None else None
    cached_gpu: dict | None = None
    if cache_path is not None:
        try:
            cached = _read_json(cache_path)
            if cached and isinstance(cached.get("gpu"), dict):
                cached_gpu = cached["gpu"]
                saved_at = float(cached.get("saved_at_epoch") or 0.0)
                if time.time() - saved_at <= _GPU_CACHE_TTL_SECONDS:
                    return dict(cached_gpu)
        except Exception:
            cached_gpu = None
    fields = (
        "name",
        "memory.total",
        "memory.used",
        "memory.free",
        "utilization.gpu",
        "utilization.memory",
        "temperature.gpu",
        "power.draw",
    )
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    kwargs: dict = {
        "capture_output": True,
        "text": True,
        "timeout": _GPU_COMMAND_TIMEOUT_SECONDS,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(cmd, **kwargs)
    except Exception:
        return dict(cached_gpu) if cached_gpu is not None else None
    if getattr(proc, "returncode", 1) != 0:
        return dict(cached_gpu) if cached_gpu is not None else None
    lines = [
        line.strip()
        for line in str(getattr(proc, "stdout", "") or "").splitlines()
        if line.strip()
    ]
    if not lines:
        return dict(cached_gpu) if cached_gpu is not None else None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < len(fields):
        return dict(cached_gpu) if cached_gpu is not None else None
    def _rounded(value):
        number = _optional_float(value)
        return round(number, 1) if number is not None else None

    gpu = {
        "name": parts[0],
        "memory_total_mb": _rounded(parts[1]),
        "memory_used_mb": _rounded(parts[2]),
        "memory_free_mb": _rounded(parts[3]),
        "utilization_gpu_pct": _rounded(parts[4]),
        "utilization_memory_pct": _rounded(parts[5]),
        "temperature_c": _rounded(parts[6]),
        "power_w": _rounded(parts[7]),
    }
    if cache_path is not None:
        try:
            _atomic_write_json(
                cache_path,
                {"saved_at_epoch": time.time(), "gpu": gpu},
            )
        except Exception:
            pass
    return gpu


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.replace(tmp, path)
        except OSError:
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
            os.rename(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _atomic_write_json(path: Path, obj: dict) -> None:
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def _read_json(path: Path) -> dict | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _ensure_layout(root: Path) -> None:
    for name in ("incoming", "jobs", "out", "logs", "tmp", "workers", "locks"):
        (root / name).mkdir(parents=True, exist_ok=True)


def _pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
                return bool(ok and code.value == STILL_ACTIVE)
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


_ASSET_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _chunk_asset_dir(chunk_path: Path) -> Path:
    return chunk_path.with_name(f"{chunk_path.stem}.assets")


def _chunk_asset_manifest(chunk_path: Path) -> Path:
    return chunk_path.with_suffix(".assets.json")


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


def _acquire_file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+b")
    try:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"x")
            fh.flush()
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except Exception:
        fh.close()
        return None


def _release_file_lock(fh) -> None:
    try:
        if fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
    finally:
        try:
            fh.close()
        except Exception:
            pass


def _acquire_job_lock(root: Path, key: str):
    return _acquire_file_lock(root / "locks" / f"{key}.lock")


def _worker_status_path(root: Path, pid: int) -> Path:
    return root / "workers" / f"{int(pid)}.json"


def _active_workers(root: Path) -> list[dict]:
    workers_dir = root / "workers"
    if not workers_dir.exists():
        return []
    active: list[dict] = []
    for path in workers_dir.glob("*.json"):
        rec = _read_json(path)
        if not rec:
            try:
                path.unlink()
            except OSError:
                pass
            continue
        try:
            pid = int(rec.get("pid") or path.stem)
        except Exception:
            pid = 0
        if not _pid_alive(pid):
            try:
                path.unlink()
            except OSError:
                pass
            continue
        rec["pid"] = pid
        active.append(rec)
    active.sort(key=lambda r: int(r.get("pid") or 0))
    return active


def _apply_worker_priority(priority: str) -> str:
    requested = str(priority or "below_normal").strip().lower().replace("-", "_")
    if requested in ("belownormal", "below"):
        requested = "below_normal"
    if requested not in ("normal", "below_normal", "idle"):
        requested = "below_normal"
    if os.name == "nt":
        constants = {"idle": 0x40, "below_normal": 0x4000, "normal": 0x20}
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel32.SetPriorityClass.restype = ctypes.c_int
            handle = kernel32.GetCurrentProcess()
            ok = kernel32.SetPriorityClass(handle, constants[requested])
            return requested if ok else "normal"
        except Exception:
            return "normal"
    try:
        nice_value = {"normal": 0, "below_normal": 10, "idle": 19}[requested]
        if nice_value:
            os.nice(nice_value)
        return requested
    except Exception:
        return "normal"

def _chunk_ranges(page_count: int, chunk_pages: int) -> list[tuple[int, int]]:
    if page_count <= 0:
        return [(1, 0)]
    step = max(1, int(chunk_pages))
    return [
        (first, min(page_count, first + step - 1))
        for first in range(1, page_count + 1, step)
    ]


def _rate_and_eta(
    history: list[dict], pages_done: int, pages_total: int, *, window: int = 5
) -> tuple[float | None, float | None]:
    recent = [h for h in history[-max(1, window):] if isinstance(h, dict)]
    pages = sum(int(h.get("pages") or 0) for h in recent)
    seconds = sum(float(h.get("seconds") or 0) for h in recent)
    if pages <= 0 or seconds <= 0:
        return (None, None)
    rate = pages / (seconds / 60.0)
    remaining = max(0, int(pages_total) - int(pages_done))
    eta = remaining / (rate / 60.0) if rate > 0 else None
    return (rate, eta)


def _compact_stage_totals(stages: dict | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(stages, dict):
        return out
    for name, info in stages.items():
        total = info
        if isinstance(info, dict):
            total = info.get("total_s")
            if total is None:
                total = info.get("total")
        try:
            out[str(name)] = round(float(total), 3)
        except (TypeError, ValueError):
            continue
    return out


def _normalize_formula_perf(formula: dict | None) -> dict:
    if not isinstance(formula, dict):
        return {}
    tokens = int(formula.get("vlm_tokens") or 0)
    seconds = float(formula.get("vlm_seconds") or 0.0)
    formula_elements = int(formula.get("formula_elements") or 0)
    code_elements = int(formula.get("code_elements") or 0)
    return {
        "elements": formula_elements + code_elements,
        "formula_elements": formula_elements,
        "code_elements": code_elements,
        "vlm_batches": int(formula.get("vlm_batches") or 0),
        "vlm_tokens": tokens,
        "vlm_seconds": round(seconds, 3),
        "tokens_per_s": round(tokens / seconds, 2)
        if seconds > 0 and tokens > 0
        else None,
        "vlm_errors": int(formula.get("vlm_errors") or 0),
        "vlm_stop_reasons": dict(formula.get("vlm_stop_reasons") or {}),
    }


def _make_performance_record(
    job_key: str, history_record: dict, *, eta_seconds: float | None = None
) -> dict:
    gpu = history_record.get("gpu")
    if isinstance(gpu, dict):
        gpu = {
            "device": gpu.get("device"),
            "total_mb": gpu.get("total_mb"),
            "allocated_mb": gpu.get("allocated_mb"),
            "reserved_mb": gpu.get("reserved_mb"),
            "peak_allocated_mb": gpu.get("peak_allocated_mb"),
            "peak_reserved_mb": gpu.get("peak_reserved_mb"),
        }
    else:
        gpu = None
    memory = history_record.get("memory")
    if not isinstance(memory, dict):
        memory = None
    try:
        seconds = round(float(history_record.get("seconds") or 0.0), 3)
    except (TypeError, ValueError):
        seconds = 0.0
    try:
        rate = history_record.get("pages_per_min")
        rate = round(float(rate), 3) if rate is not None else None
    except (TypeError, ValueError):
        rate = None
    eta_value = (
        eta_seconds
        if eta_seconds is not None
        else history_record.get("eta_seconds")
    )
    return {
        "finished_at": history_record.get("finished_at"),
        "job": job_key,
        "chunk": history_record.get("number") or history_record.get("chunk"),
        "chunk_total": history_record.get("total") or history_record.get("chunk_total"),
        "first": history_record.get("first"),
        "last": history_record.get("last"),
        "pages": int(history_record.get("pages") or 0),
        "seconds": seconds,
        "pages_per_min": rate,
        "stages": _compact_stage_totals(history_record.get("stages")),
        "formula": _normalize_formula_perf(history_record.get("formula")),
        "gpu": gpu,
        "memory": memory,
        "eta_seconds": round(float(eta_value), 1)
        if eta_value is not None
        else None,
    }


def _append_performance_record(root: Path, record: dict) -> None:
    path = root / "logs" / "performance.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = (
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
    except Exception:
        # Performance history must never break conversion.
        pass


def _read_performance_records(root: Path) -> list[dict]:
    path = root / "logs" / "performance.jsonl"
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
                if isinstance(obj, dict) and obj.get("job"):
                    records.append(obj)
    except OSError:
        return []
    return records


def _sync_performance_history(root: Path, job_key: str, history: list) -> None:
    """Persist any chunk history records not yet present in performance.jsonl.

    This also backfills history after a worker upgrade/restart, where older
    chunks may only exist in jobs/<key>/status.json.
    """
    existing: set[tuple] = set()
    for rec in _read_performance_records(root):
        existing.add((rec.get("job"), rec.get("chunk"), rec.get("finished_at")))
    for item in history or []:
        if not isinstance(item, dict):
            continue
        rec = _make_performance_record(job_key, item)
        sig = (rec.get("job"), rec.get("chunk"), rec.get("finished_at"))
        if sig in existing:
            continue
        _append_performance_record(root, rec)
        existing.add(sig)


def _chunk_filename(index: int, first: int, last: int) -> str:
    return f"chunk-{index:05d}-{first:06d}-{last:06d}.md"


def _prepare_job_chunks(
    root: Path, key: str, manifest: dict
) -> tuple[Path, list[Path], list[tuple[int, int, int, Path]]]:
    page_count = int(manifest.get("page_count") or 0)
    chunk_pages = int((manifest.get("pipeline") or {}).get("chunk_pages") or 20)
    ranges = _chunk_ranges(page_count, chunk_pages)
    job_dir = root / "jobs" / key
    meta_path = job_dir / "chunk-meta.json"
    wanted = {
        "format": 2,
        "attachment_key": key,
        "source_size": int(manifest.get("source_size") or 0),
        "source_mtime_ns": int(manifest.get("source_mtime_ns") or 0),
        "engine_version": str(manifest.get("engine_version") or ""),
        "page_count": page_count,
        "chunk_pages": chunk_pages,
        "ranges": [list(r) for r in ranges],
    }
    reset = False
    try:
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing != wanted:
            reset = True
    except Exception:
        reset = True
    if reset:
        shutil.rmtree(job_dir, ignore_errors=True)
        job_dir.mkdir(parents=True, exist_ok=True)
        _write_json_raw(meta_path, wanted)
    else:
        job_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    missing: list[tuple[int, int, int, Path]] = []
    expected = {meta_path.name}
    for idx, (first, last) in enumerate(ranges):
        name = _chunk_filename(idx, first, last)
        p = job_dir / name
        paths.append(p)
        expected.add(name)
        expected.add(_chunk_asset_manifest(p).name)
        expected.add(_chunk_asset_dir(p).name)
        if not _validate_chunk_files(p):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
            try:
                mp = _chunk_asset_manifest(p)
                if mp.exists():
                    mp.unlink()
            except OSError:
                pass
            shutil.rmtree(_chunk_asset_dir(p), ignore_errors=True)
            missing.append((idx, first, last, p))
    for p in list(job_dir.iterdir()):
        if p.name in expected:
            continue
        if p.name.startswith("chunk-"):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                try:
                    p.unlink()
                except OSError:
                    pass
    return job_dir, paths, missing

def _write_json_raw(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _write_worker_status(root: Path, pid: int, **fields) -> None:
    path = _worker_status_path(root, pid)
    existing = _read_json(path) or {}
    if "started_at" not in existing:
        existing["started_at"] = _now_iso()
    existing.update({"pid": int(pid), "updated_at": _now_iso(), **fields})
    _atomic_write_json(path, existing)


def _log(msg: str) -> None:
    print(f"[{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _history_path(root: Path) -> Path:
    return root / "logs" / "history.jsonl"


def _append_history(root: Path, event: str, **fields) -> None:
    """Append a durable lifecycle/timing/failure record to logs/history.jsonl.

    This file is intentionally append-only and is never removed by worker
    cleanup, ack or drop; it survives job/output cleanup and server restarts.
    """
    record = {
        "schema": "shadowshelf-history-v1",
        "timestamp": _now_iso(),
        "event": str(event),
        **fields,
    }
    try:
        path = _history_path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = (
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        )
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
    except Exception:
        # Durable history must never break conversion.
        pass


def _read_history_records(root: Path) -> list[dict]:
    path = _history_path(root)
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
                if isinstance(obj, dict) and obj.get("event"):
                    records.append(obj)
    except OSError:
        return []
    return records


def _manifest_history_fields(manifest: dict) -> dict:
    """Stable metadata that describes a conversion job."""
    fields = {
        "job": manifest.get("attachment_key"),
        "citekey": manifest.get("citekey"),
        "asset_name": manifest.get("asset_name"),
        "source_name": manifest.get("source_name"),
        "source_size": manifest.get("source_size"),
        "source_mtime_ns": manifest.get("source_mtime_ns"),
        "page_count": manifest.get("page_count"),
        "engine_version": manifest.get("engine_version"),
        "queued_at": manifest.get("queued_at"),
        "pipeline": manifest.get("pipeline") or {},
        "priority": _manifest_priority(manifest),
        "kind": _manifest_kind(manifest),
    }
    for name in ("source_path", "output_dir", "cwd"):
        if manifest.get(name) is not None:
            fields[name] = manifest.get(name)
    return fields


def _converter_config(manifest: dict) -> dict:
    p = manifest.get("pipeline") or {}
    return {
        "threads": int(p.get("threads") or 4),
        "do_ocr": bool(p.get("ocr", True)),
        "ocr_lang": str(p.get("ocr_lang") or "eng+deu"),
        "do_formula": bool(p.get("formula", True)),
        "formula_max_tokens": int(p.get("formula_max_tokens") or 512),
        "device": str(p.get("device") or "cpu"),
        "batch_size": int(p.get("batch_size") or 4),
        "tesseract_cmd": p.get("tesseract_cmd") or None,
        "tessdata_prefix": p.get("tessdata_prefix") or None,
        "extract_images": bool(p.get("image_assets", True)),
    }


def _load_cached_converter(
    converters: dict, manifest: dict, *, root: Path | None = None
):
    cfg = _converter_config(manifest)
    key = tuple(sorted(cfg.items()))
    conv = converters.get(key)
    if conv is None:
        from docling.datamodel.accelerator_options import AcceleratorOptions  # noqa: F401

        device = cfg["device"]
        if device.startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    _log("CUDA requested but not available; falling back to CPU")
                    cfg = dict(cfg, device="cpu")
                    key = tuple(sorted(cfg.items()))
            except Exception:
                _log("torch unavailable while checking CUDA; falling back to CPU")
                cfg = dict(cfg, device="cpu")
                key = tuple(sorted(cfg.items()))
        try:
            fdtype = dw.formula_dtype_for_device(cfg.get("device"), None)
        except Exception:
            fdtype = None
        _log(
            f"loading Docling converter config={cfg} "
            f"formula_dtype={fdtype or 'model-default'}"
        )
        t_load = time.monotonic()
        conv = dw.load_converter(**cfg)
        load_seconds = time.monotonic() - t_load
        gpu = dw._collect_gpu_stats()
        gpu_note = ""
        if gpu:
            gpu_note = (
                f" vram reserved={float(gpu.get('reserved_mb') or 0) / 1024:.2f}GB"
                f" allocated={float(gpu.get('allocated_mb') or 0) / 1024:.2f}GB"
                f"/{float(gpu.get('total_mb') or 0) / 1024:.2f}GB"
            )
        _log(
            f"Docling converter loaded in {dw.format_duration(load_seconds)}{gpu_note}"
        )
        if root is not None:
            _append_history(
                root,
                "converter_loaded",
                pid=os.getpid(),
                load_seconds=round(load_seconds, 3),
                formula_dtype=fdtype,
                config=cfg,
                gpu=gpu,
            )
        converters[key] = conv
    return conv


def _write_out_error(root: Path, key: str, manifest: dict, error: str, duration: float) -> None:
    obj = {
        "attachment_key": key,
        "state": "error",
        "error": error,
        "engine_version": manifest.get("engine_version"),
        "source_size": manifest.get("source_size"),
        "source_mtime_ns": manifest.get("source_mtime_ns"),
        "page_count": manifest.get("page_count"),
        "duration": duration,
        "updated_at": _now_iso(),
        **_manifest_status_fields(manifest),
    }
    _atomic_write_json(root / "out" / f"{key}.json", obj)


def _process_job(
    root: Path,
    key: str,
    manifest: dict,
    converters: dict,
    *,
    priority: str = "below_normal",
) -> None:
    incoming_pdf = root / "incoming" / f"{key}.pdf"
    incoming_json = root / "incoming" / f"{key}.json"
    out_md = root / "out" / f"{key}.md"
    out_json = root / "out" / f"{key}.json"
    out_zip = root / "out" / f"{key}.assets.zip"
    pid = os.getpid()
    started = time.monotonic()
    started_at = _now_iso()
    job_status_path = root / "jobs" / key / "status.json"
    status: dict | None = None
    history: list[dict] = []
    measured_seconds = 0.0
    measured_pages = 0
    pages_done = 0
    pages_total = 0
    chunks_converted_run = 0
    incoming_dir = root / "incoming"
    try:
        known_incoming = {p.name for p in incoming_dir.glob("*.json")}
    except OSError:
        known_incoming = set()
    try:
        if not key or not _KEY_RE.fullmatch(key):
            raise ValueError(f"invalid attachment key: {key!r}")
        if not incoming_pdf.exists():
            raise FileNotFoundError(f"incoming PDF missing: {incoming_pdf}")
        converter = _load_cached_converter(converters, manifest, root=root)
        pipeline = manifest.get("pipeline") or {}
        asset_name = str(
            manifest.get("asset_name") or manifest.get("citekey") or key
        )
        asset_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", asset_name).strip(".") or key
        asset_prefix = f"assets/{asset_name}"
        image_ocr = bool(pipeline.get("image_ocr", True))
        ocr_lang = str(pipeline.get("ocr_lang") or "eng+deu")
        tesseract_cmd = pipeline.get("tesseract_cmd") or None
        tessdata_prefix = pipeline.get("tessdata_prefix") or None
        job_dir, paths, missing = _prepare_job_chunks(root, key, manifest)
        total = len(paths)
        done = total - len(missing)
        page_count = int(manifest.get("page_count") or 0)
        chunk_pages = int(pipeline.get("chunk_pages") or 20)
        ranges = _chunk_ranges(page_count, chunk_pages)
        pages_total = sum(max(0, last - first + 1) for first, last in ranges)
        missing_indices = {idx for idx, _, _, _ in missing}
        pages_done = sum(
            max(0, last - first + 1)
            for idx, (first, last) in enumerate(ranges)
            if idx not in missing_indices
        )
        previous = _read_json(job_status_path) or {}
        same_source = (
            previous.get("source_size") == manifest.get("source_size")
            and previous.get("source_mtime_ns") == manifest.get("source_mtime_ns")
        )
        if same_source:
            history = [
                h
                for h in (previous.get("chunk_history") or [])
                if isinstance(h, dict)
            ][-20:]
            try:
                measured_seconds = float(previous.get("measured_seconds") or 0)
                measured_pages = int(previous.get("measured_pages") or 0)
            except (TypeError, ValueError):
                measured_seconds = 0.0
                measured_pages = 0
        initial_rate, initial_eta = _rate_and_eta(history, pages_done, pages_total)
        status = {
            "attachment_key": key,
            "state": "running",
            "chunks_done": done,
            "chunks_total": total,
            "pages_done": pages_done,
            "pages_total": pages_total,
            "started_at": started_at,
            "updated_at": _now_iso(),
            "duration": 0.0,
            "engine_version": manifest.get("engine_version"),
            "source_size": manifest.get("source_size"),
            "source_mtime_ns": manifest.get("source_mtime_ns"),
            "page_count": manifest.get("page_count"),
            "worker_pid": pid,
            "current_chunk": None,
            "last_chunk": previous.get("last_chunk") if same_source else None,
            "chunk_history": history,
            "measured_seconds": round(measured_seconds, 3),
            "measured_pages": measured_pages,
            "pages_per_min": round(initial_rate, 3) if initial_rate else None,
            "eta_seconds": round(initial_eta, 1) if initial_eta is not None else None,
            **_manifest_status_fields(manifest),
        }
        _atomic_write_json(job_status_path, status)
        _write_worker_status(
            root,
            pid,
            priority=priority,
            state="running",
            current_key=key,
            chunks_done=done,
            chunks_total=total,
            pages_done=pages_done,
            pages_total=pages_total,
            current_chunk=None,
            last_chunk=status.get("last_chunk"),
            measured_seconds=status["measured_seconds"],
            measured_pages=measured_pages,
            pages_per_min=status.get("pages_per_min"),
            eta_seconds=status.get("eta_seconds"),
            started_at=started_at,
            worker_pid=pid,
        )
        _append_history(
            root,
            "job_start",
            pid=pid,
            chunks_total=total,
            chunks_done=done,
            chunks_cached=done,
            chunks_missing=len(missing),
            pages_total=pages_total,
            pages_done=pages_done,
            resumed=bool(done),
            started_at=started_at,
            **_manifest_history_fields(manifest),
        )
        _log(
            f"job {key}: {done}/{total} chunks already cached, "
            f"{len(missing)} to convert ({pages_done}/{pages_total} pages)"
        )
        for idx, first, last, out_path in missing:
            chunk_number = idx + 1
            chunk_page_count = max(0, last - first + 1)
            chunk_started_at = _now_iso()
            current_chunk = {
                "index": idx,
                "number": chunk_number,
                "total": total,
                "first": first,
                "last": last,
                "pages": chunk_page_count,
                "started_at": chunk_started_at,
            }
            status.update(
                {
                    "current_chunk": current_chunk,
                    "duration": time.monotonic() - started,
                    "updated_at": chunk_started_at,
                }
            )
            _atomic_write_json(job_status_path, status)
            _write_worker_status(
                root,
                pid,
                priority=priority,
                state="running",
                current_key=key,
                chunks_done=done,
                chunks_total=total,
                pages_done=pages_done,
                pages_total=pages_total,
                current_chunk=current_chunk,
                last_chunk=status.get("last_chunk"),
                measured_seconds=status.get("measured_seconds"),
                measured_pages=status.get("measured_pages"),
                pages_per_min=status.get("pages_per_min"),
                eta_seconds=status.get("eta_seconds"),
                started_at=started_at,
            )
            _log(
                f"job {key}: chunk {chunk_number}/{total} pages {first}-{last} "
                f"({chunk_page_count}p, {done}/{total} chunks, "
                f"{pages_done}/{pages_total} pages)"
            )
            chunk_started = time.monotonic()
            res = dw.convert_chunk(
                converter,
                {
                    "pdf": str(incoming_pdf),
                    "first": first,
                    "last": last,
                    "out": str(out_path),
                    "asset_dir": str(_chunk_asset_dir(out_path)),
                    "asset_rel_prefix": asset_prefix,
                    "image_ocr": image_ocr,
                    "ocr_lang": ocr_lang,
                    "tesseract_cmd": tesseract_cmd,
                    "tessdata_prefix": tessdata_prefix,
                },
            )
            chunk_elapsed = time.monotonic() - chunk_started
            if not _validate_chunk_files(out_path):
                raise RuntimeError(
                    f"docling produced incomplete chunk output/assets for {out_path.name}"
                )
            perf = res.get("perf") if isinstance(res.get("perf"), dict) else None
            if perf is None:
                elapsed_res = float(res.get("elapsed") or chunk_elapsed)
                perf = {
                    "elapsed": round(elapsed_res, 3),
                    "pages": chunk_page_count,
                    "pages_per_min": round(
                        chunk_page_count / (elapsed_res / 60.0), 3
                    )
                    if elapsed_res > 0
                    else 0.0,
                    "convert_seconds": None,
                    "postprocess_seconds": None,
                    "stages": {},
                    "formula": {},
                    "gpu": None,
                    "memory": None,
                }
            else:
                perf = dict(perf)
                if not perf.get("elapsed"):
                    perf["elapsed"] = round(chunk_elapsed, 3)
                if not perf.get("pages"):
                    perf["pages"] = chunk_page_count
                elapsed_value = float(perf.get("elapsed") or 0)
                if not perf.get("pages_per_min") and elapsed_value > 0:
                    perf["pages_per_min"] = round(
                        chunk_page_count / (elapsed_value / 60.0), 3
                    )
            chunk_elapsed = float(perf.get("elapsed") or chunk_elapsed)
            done += 1
            chunks_converted_run += 1
            pages_done = min(pages_total, pages_done + chunk_page_count)
            measured_seconds += chunk_elapsed
            measured_pages += chunk_page_count
            record = {
                "index": idx,
                "number": chunk_number,
                "total": total,
                "first": first,
                "last": last,
                "pages": chunk_page_count,
                "seconds": round(chunk_elapsed, 3),
                "pages_per_min": perf.get("pages_per_min"),
                "finished_at": _now_iso(),
                "stages": perf.get("stages") or {},
                "formula": perf.get("formula") or {},
                "gpu": perf.get("gpu"),
                "memory": perf.get("memory"),
                "convert_seconds": perf.get("convert_seconds"),
                "postprocess_seconds": perf.get("postprocess_seconds"),
            }
            history = (history + [record])[-20:]
            rate, eta = _rate_and_eta(history, pages_done, pages_total)
            record["eta_seconds"] = round(eta, 1) if eta is not None else None
            duration = time.monotonic() - started
            status.update(
                {
                    "chunks_done": done,
                    "chunks_total": total,
                    "pages_done": pages_done,
                    "pages_total": pages_total,
                    "duration": duration,
                    "updated_at": _now_iso(),
                    "current_chunk": None,
                    "last_chunk": perf,
                    "chunk_history": history,
                    "measured_seconds": round(measured_seconds, 3),
                    "measured_pages": measured_pages,
                    "pages_per_min": round(rate, 3) if rate else None,
                    "eta_seconds": round(eta, 1) if eta is not None else None,
                }
            )
            _atomic_write_json(job_status_path, status)
            _write_worker_status(
                root,
                pid,
                priority=priority,
                state="running",
                current_key=key,
                chunks_done=done,
                chunks_total=total,
                pages_done=pages_done,
                pages_total=pages_total,
                current_chunk=None,
                last_chunk=perf,
                measured_seconds=status["measured_seconds"],
                measured_pages=measured_pages,
                pages_per_min=status["pages_per_min"],
                eta_seconds=status["eta_seconds"],
                started_at=started_at,
            )
            _sync_performance_history(root, key, history)
            perf_line = dw.format_chunk_perf(perf)
            eta_note = f" | eta {dw.format_duration(eta)}" if eta is not None else ""
            _log(
                f"job {key}: chunk {chunk_number}/{total} pages {first}-{last} done: "
                f"{perf_line}{eta_note}"
            )
            current_priority = _manifest_priority(manifest)
            pending_higher = _new_higher_priority_pending(
                root, known_incoming, current_priority
            )
            if pending_higher is not None:
                # Yield at the chunk boundary to a newly queued higher-priority
                # job (for example a `single` PDF). Completed chunks and the
                # incoming manifest stay intact so this job resumes later.
                pause_now = _now_iso()
                status.update(
                    {
                        "state": "queued",
                        "paused": True,
                        "paused_at": pause_now,
                        "pause_reason": (
                            f"higher priority job {pending_higher[0]} "
                            f"(priority {pending_higher[1]})"
                        ),
                        "duration": time.monotonic() - started,
                        "updated_at": pause_now,
                        "current_chunk": None,
                        "worker_pid": None,
                    }
                )
                _atomic_write_json(job_status_path, status)
                _append_history(
                    root,
                    "job_paused",
                    pid=pid,
                    pending_job=pending_higher[0],
                    pending_priority=pending_higher[1],
                    chunks_done=done,
                    chunks_total=total,
                    pages_done=pages_done,
                    pages_total=pages_total,
                    paused_at=pause_now,
                    **_manifest_history_fields(manifest),
                )
                _log(
                    f"job {key}: paused after chunk {chunk_number}/{total}; "
                    f"higher priority job {pending_higher[0]} "
                    f"(priority {pending_higher[1]}) is queued"
                )
                _write_worker_status(
                    root,
                    pid,
                    priority=priority,
                    state="idle",
                    current_key=None,
                    chunks_done=0,
                    chunks_total=0,
                    pages_done=0,
                    pages_total=0,
                    current_chunk=None,
                    last_chunk=None,
                    measured_seconds=0.0,
                    measured_pages=0,
                    pages_per_min=None,
                    eta_seconds=None,
                )
                return "paused"
        parts = []
        asset_files: dict[str, Path] = {}
        for p in paths:
            if not _validate_chunk_files(p):
                raise RuntimeError(f"missing or invalid chunk files {p.name}")
            parts.append(p.read_text(encoding="utf-8").strip())
            for name in _load_chunk_asset_manifest(p):
                if name in asset_files:
                    raise RuntimeError(f"duplicate figure asset filename {name}")
                asset_files[name] = _chunk_asset_dir(p) / name
        body = dw.clean_docling_markdown("\n\n".join(x for x in parts if x))
        tmp_zip = out_zip.with_name(
            f".{out_zip.name}.tmp-{pid}-{time.time_ns()}"
        )
        try:
            with zipfile.ZipFile(
                tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as zf:
                for name, src in sorted(asset_files.items()):
                    zf.write(src, arcname=name)
            try:
                os.replace(tmp_zip, out_zip)
            except OSError:
                try:
                    if out_zip.exists():
                        out_zip.unlink()
                except OSError:
                    pass
                os.rename(tmp_zip, out_zip)
        finally:
            try:
                if tmp_zip.exists():
                    tmp_zip.unlink()
            except OSError:
                pass
        _atomic_write_text(out_md, body)
        duration = time.monotonic() - started
        overall_rate = (
            round(measured_pages / (measured_seconds / 60.0), 3)
            if measured_seconds > 0 and measured_pages > 0
            else None
        )
        out_perf = {
            "measured_seconds": round(measured_seconds, 3),
            "measured_pages": measured_pages,
            "pages_per_min": overall_rate,
            "last_chunk": (status or {}).get("last_chunk"),
        }
        out_obj = {
            "attachment_key": key,
            "state": "done",
            "engine_version": manifest.get("engine_version"),
            "source_size": manifest.get("source_size"),
            "source_mtime_ns": manifest.get("source_mtime_ns"),
            "page_count": manifest.get("page_count"),
            "chunks_done": total,
            "chunks_total": total,
            "pages_done": pages_total,
            "pages_total": pages_total,
            "duration": duration,
            "chars": len(body),
            "figures": len(asset_files),
            "assets_zip": out_zip.name,
            "assets_count": len(asset_files),
            "perf": out_perf,
            "completed_at": _now_iso(),
            "updated_at": _now_iso(),
            **_manifest_status_fields(manifest),
        }
        _atomic_write_json(out_json, out_obj)
        _append_history(
            root,
            "job_done",
            pid=pid,
            chunks_done=total,
            chunks_total=total,
            chunks_converted_this_run=chunks_converted_run,
            pages_done=pages_total,
            pages_total=pages_total,
            duration_seconds=round(duration, 3),
            chars=len(body),
            figures=len(asset_files),
            assets_count=len(asset_files),
            assets_zip=out_zip.name,
            measured_seconds=out_perf["measured_seconds"],
            measured_pages=out_perf["measured_pages"],
            pages_per_min=out_perf["pages_per_min"],
            completed_at=out_obj["completed_at"],
            **_manifest_history_fields(manifest),
        )
        # Free server-side temporary artefacts; out/ remains until local pull.
        shutil.rmtree(job_dir, ignore_errors=True)
        for p in (incoming_pdf, incoming_json):
            try:
                p.unlink()
            except OSError:
                pass
        perf_note = (
            f", {overall_rate:.2f} p/min measured" if overall_rate else ""
        )
        _log(
            f"job {key}: done, {len(body)} chars, {len(asset_files)} assets, "
            f"{duration:.1f}s{perf_note}"
        )
        _write_worker_status(
            root,
            pid,
            priority=priority,
            state="idle",
            current_key=None,
            chunks_done=0,
            chunks_total=0,
            pages_done=0,
            pages_total=0,
            current_chunk=None,
            last_chunk=None,
            measured_seconds=0.0,
            measured_pages=0,
            pages_per_min=None,
            eta_seconds=None,
        )
        return "done"
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=12)}"
        duration = time.monotonic() - started
        failed_chunk = status.get("current_chunk") if status is not None else None
        manifest_pages = int(manifest.get("page_count") or 0)
        manifest_chunk_pages = int(
            (manifest.get("pipeline") or {}).get("chunk_pages") or 20
        )
        manifest_chunks = len(_chunk_ranges(manifest_pages, manifest_chunk_pages))
        _log(f"job {key}: ERROR {err}")
        _append_history(
            root,
            "job_error",
            pid=pid,
            error=err,
            error_type=type(exc).__name__,
            duration_seconds=round(duration, 3),
            chunks_done=int((status or {}).get("chunks_done") or 0),
            chunks_total=int((status or {}).get("chunks_total") or manifest_chunks),
            chunks_converted_this_run=chunks_converted_run,
            pages_done=int((status or {}).get("pages_done") or 0),
            pages_total=int((status or {}).get("pages_total") or manifest_pages),
            current_chunk=failed_chunk,
            last_chunk=(status or {}).get("last_chunk"),
            **_manifest_history_fields(manifest),
        )
        try:
            if status is not None:
                status.update(
                    {
                        "state": "error",
                        "error": err,
                        "duration": duration,
                        "updated_at": _now_iso(),
                        "worker_pid": pid,
                        "current_chunk": None,
                    }
                )
                error_status = status
            else:
                error_status = {
                    "attachment_key": key,
                    "state": "error",
                    "error": err,
                    "duration": duration,
                    "updated_at": _now_iso(),
                    "worker_pid": pid,
                }
            _atomic_write_json(job_status_path, error_status)
        except Exception:
            pass
        try:
            _write_out_error(root, key, manifest, err, duration)
            for p in (out_md, out_zip):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        except Exception:
            pass
        # Remove pending input so the worker does not loop on a failed job; job
        # chunks remain for a later retry if push uploads it again.
        for p in (incoming_pdf, incoming_json):
            try:
                p.unlink()
            except OSError:
                pass
        _write_worker_status(
            root,
            pid,
            priority=priority,
            state="idle",
            current_key=None,
            chunks_done=0,
            chunks_total=0,
            pages_done=0,
            pages_total=0,
            current_chunk=None,
            last_chunk=None,
            measured_seconds=0.0,
            measured_pages=0,
            pages_per_min=None,
            eta_seconds=None,
            last_error=f"{key}: {err.splitlines()[0] if err else ''}",
        )
        return "error"

def _pending_manifests(root: Path) -> list[tuple[Path, dict]]:
    items: list[tuple[int, float, Path, dict]] = []
    incoming = root / "incoming"
    if not incoming.exists():
        return []
    for mpath in incoming.glob("*.json"):
        manifest = _read_json(mpath)
        if not manifest:
            continue
        key = str(manifest.get("attachment_key") or mpath.stem)
        if not _KEY_RE.fullmatch(key):
            continue
        out_json = root / "out" / f"{key}.json"
        out_md = root / "out" / f"{key}.md"
        out_zip = root / "out" / f"{key}.assets.zip"
        existing = _read_json(out_json) if out_json.exists() else None
        done_ok = bool(existing and existing.get("state") == "done" and out_md.exists())
        if done_ok:
            zip_name = str(existing.get("assets_zip") or out_zip.name)
            if int(existing.get("assets_count") or 0) > 0 or existing.get("assets_zip"):
                done_ok = (root / "out" / zip_name).exists()
        if done_ok:
            # Duplicate upload of an already completed job.
            for p in (mpath, root / "incoming" / f"{key}.pdf"):
                try:
                    p.unlink()
                except OSError:
                    pass
            continue
        if existing and existing.get("state") in ("done", "error"):
            for p in (out_json, out_md, out_zip):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        try:
            mtime = mpath.stat().st_mtime
        except OSError:
            mtime = 0.0
        items.append((_manifest_priority(manifest), mtime, mpath, manifest))
    # Higher priority runs first (single=100 before zotero=10); equal priority
    # jobs run in the order they were queued.
    items.sort(key=lambda x: (-x[0], x[1], x[2].name))
    return [(p, m) for _, _, p, m in items]


def _new_higher_priority_pending(
    root: Path, known_incoming: set[str], current_priority: int
) -> tuple[str, int] | None:
    """Find a newly queued manifest with a strictly higher priority.

    Only files that appeared in incoming/ after the current job started are
    examined, so a large existing backlog does not slow down chunk conversion.
    """
    incoming = root / "incoming"
    try:
        paths = list(incoming.glob("*.json"))
    except OSError:
        return None
    for mpath in paths:
        if mpath.name in known_incoming:
            continue
        manifest = _read_json(mpath)
        if not manifest:
            continue
        key = str(manifest.get("attachment_key") or mpath.stem)
        if not _KEY_RE.fullmatch(key):
            continue
        priority = _manifest_priority(manifest)
        if priority <= current_priority:
            continue
        out_json = root / "out" / f"{key}.json"
        out_md = root / "out" / f"{key}.md"
        existing = _read_json(out_json) if out_json.exists() else None
        if existing and existing.get("state") == "done" and out_md.exists():
            continue
        return key, priority
    return None


def cmd_worker(args: argparse.Namespace) -> int:
    root = Path(args.root)
    _ensure_layout(root)
    # Keep model loading local; setup pre-caches the models on the server.
    # Keep all caches and temporary conversion files inside the shadowshelf
    # project directory on the server.
    os.environ.setdefault("HF_HOME", str(root / ".cache" / "huggingface"))
    tmp_dir = root / "tmp"
    for env_name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[env_name] = str(tmp_dir)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    # Avoid Transformers 5 hub-kernel downloads on CUDA (e.g.
    # kernels-community/activation) in offline mode.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    pid = os.getpid()
    actual_priority = _apply_worker_priority(
        getattr(args, "priority", "below_normal")
    )
    _write_worker_status(
        root,
        pid,
        priority=actual_priority,
        state="starting",
        current_key=None,
        chunks_done=0,
        chunks_total=0,
    )
    worker_started = time.monotonic()
    _append_history(
        root,
        "worker_start",
        pid=pid,
        priority=actual_priority,
        remote_root=str(root),
        hostname=platform.node(),
    )
    _log(
        f"worker started pid={pid} priority={actual_priority} root={root}"
    )
    converters: dict = {}
    try:
        while True:
            did_work = False
            for mpath, manifest in _pending_manifests(root):
                key = str(manifest.get("attachment_key") or mpath.stem)
                if not _KEY_RE.fullmatch(key):
                    continue
                lock = _acquire_job_lock(root, key)
                if lock is None:
                    continue
                try:
                    if not mpath.exists():
                        continue
                    existing = _read_json(root / "out" / f"{key}.json")
                    if (
                        existing
                        and existing.get("state") == "done"
                        and (root / "out" / f"{key}.md").exists()
                    ):
                        continue
                    did_work = True
                    _process_job(
                        root,
                        key,
                        manifest,
                        converters,
                        priority=actual_priority,
                    )
                finally:
                    _release_file_lock(lock)
                break
            if did_work:
                continue
            _write_worker_status(
                root,
                pid,
                priority=actual_priority,
                state="idle",
                current_key=None,
                chunks_done=0,
                chunks_total=0,
                pages_done=0,
                pages_total=0,
                current_chunk=None,
                last_chunk=None,
                measured_seconds=0.0,
                measured_pages=0,
                pages_per_min=None,
                eta_seconds=None,
            )
            # Stay around briefly for newly pushed jobs. If another worker
            # still has pending/claimed work, remain available for the next
            # job as well.
            saw_pending = False
            for _ in range(5):
                time.sleep(1.0)
                if _pending_manifests(root):
                    saw_pending = True
                    break
            if saw_pending:
                continue
            break
        return 0
    finally:
        try:
            path = _worker_status_path(root, pid)
            if path.exists():
                path.unlink()
        except Exception:
            pass
        _append_history(
            root,
            "worker_stop",
            pid=pid,
            priority=actual_priority,
            uptime_seconds=round(time.monotonic() - worker_started, 3),
            reason="normal",
        )
        _log(f"worker stopped pid={pid}")

def _status_obj(
    root: Path, *, include_performance: bool = False, performance_limit: int = 200
) -> dict:
    now = _dt.datetime.now(_dt.timezone.utc)
    active = _active_workers(root)
    active_pids = {int(rec.get("pid") or 0) for rec in active}
    active_current = {
        str(rec.get("current_key")): int(rec.get("pid") or 0)
        for rec in active
        if rec.get("current_key")
    }
    workers: list[dict] = []
    for rec in active:
        current_chunk = rec.get("current_chunk")
        current_elapsed = (
            _elapsed_since(current_chunk.get("started_at"), now)
            if isinstance(current_chunk, dict)
            else None
        )
        workers.append(
            {
                "running": True,
                "pid": rec.get("pid"),
                "state": rec.get("state") or "running",
                "priority": rec.get("priority"),
                "current_key": rec.get("current_key"),
                "chunks_done": rec.get("chunks_done"),
                "chunks_total": rec.get("chunks_total"),
                "pages_done": rec.get("pages_done"),
                "pages_total": rec.get("pages_total"),
                "pages_per_min": rec.get("pages_per_min"),
                "eta_seconds": rec.get("eta_seconds"),
                "current_chunk": current_chunk if isinstance(current_chunk, dict) else None,
                "current_chunk_elapsed_seconds": current_elapsed,
                "last_chunk": rec.get("last_chunk"),
                "measured_seconds": rec.get("measured_seconds"),
                "measured_pages": rec.get("measured_pages"),
                "last_error": rec.get("last_error"),
                "started_at": rec.get("started_at"),
                "updated_at": rec.get("updated_at"),
            }
        )
    if workers:
        worker = dict(workers[0])
        worker["running"] = True
        worker["count"] = len(workers)
    else:
        legacy = _read_json(root / "worker-status.json") or {}
        worker = {
            "running": False,
            "pid": None,
            "state": "stopped",
            "current_key": None,
            "last_error": legacy.get("last_error"),
            "updated_at": legacy.get("updated_at"),
        }

    jobs: dict[str, dict] = {}
    incoming = root / "incoming"
    if incoming.exists():
        for mp in incoming.glob("*.json"):
            m = _read_json(mp)
            if not m:
                continue
            key = str(m.get("attachment_key") or mp.stem)
            pages_total = int(m.get("page_count") or 0)
            chunk_pages = int((m.get("pipeline") or {}).get("chunk_pages") or 20)
            jobs[key] = {
                "attachment_key": key,
                "state": "queued",
                "chunks_done": 0,
                "chunks_total": len(
                    _chunk_ranges(
                        pages_total,
                        chunk_pages,
                    )
                ),
                "chunk_pages": chunk_pages,
                "pages_done": 0,
                "pages_total": pages_total,
                "engine_version": m.get("engine_version"),
                "source_size": m.get("source_size"),
                "source_mtime_ns": m.get("source_mtime_ns"),
                "page_count": m.get("page_count"),
                "queued_at": m.get("queued_at"),
                "updated_at": m.get("queued_at"),
                **_manifest_status_fields(m),
            }
    jobs_root = root / "jobs"
    if jobs_root.exists():
        for jp in jobs_root.glob("*/status.json"):
            st = _read_json(jp)
            if not st:
                continue
            key = str(st.get("attachment_key") or jp.parent.name)
            rec = jobs.get(key, {"attachment_key": key})
            rec.update(st)
            if "pages_done" not in st:
                rec.pop("pages_done", None)
            jobs[key] = rec
    out_root = root / "out"
    if out_root.exists():
        for oj in out_root.glob("*.json"):
            obj = _read_json(oj)
            if not obj:
                continue
            key = str(obj.get("attachment_key") or oj.stem)
            rec = jobs.get(key, {"attachment_key": key})
            rec.update(obj)
            rec.setdefault("state", "done")
            jobs[key] = rec
        for om in out_root.glob("*.md"):
            key = om.stem
            if key not in jobs:
                jobs[key] = {
                    "attachment_key": key,
                    "state": "done",
                    "chunks_done": 0,
                    "chunks_total": 0,
                }

    counts = {"queued": 0, "running": 0, "done": 0, "error": 0}
    for rec in jobs.values():
        st = str(rec.get("state") or "queued")
        if st == "running":
            key = str(rec.get("attachment_key") or "")
            try:
                worker_pid = int(rec.get("worker_pid") or 0)
            except (TypeError, ValueError):
                worker_pid = 0
            # A worker that died abruptly (crash/reboot) leaves its last job
            # status at "running"; report it as queued if no live worker still
            # owns it so status does not suggest conversion is progressing.
            live_owner = worker_pid in active_pids or key in active_current
            if not live_owner:
                rec["stale"] = True
                if rec.get("worker_pid") is not None:
                    rec["stale_worker_pid"] = rec.get("worker_pid")
                st = "queued"
                rec["state"] = st
        if st not in counts:
            st = "running" if st in ("in_progress", "starting") else "queued"
            rec["state"] = st
        try:
            pt = int(rec.get("pages_total") or rec.get("page_count") or 0)
        except (TypeError, ValueError):
            pt = 0
        if rec.get("pages_total") is None:
            rec["pages_total"] = pt
        if rec.get("pages_done") is None:
            if st == "done":
                rec["pages_done"] = pt
            else:
                try:
                    chunks_done_n = int(rec.get("chunks_done") or 0)
                    chunk_pages_n = int(rec.get("chunk_pages") or 20)
                    rec["pages_done"] = min(pt, chunks_done_n * chunk_pages_n)
                except (TypeError, ValueError):
                    rec["pages_done"] = 0
        current_chunk = rec.get("current_chunk")
        if st == "running" and isinstance(current_chunk, dict):
            rec["current_chunk_elapsed_seconds"] = _elapsed_since(
                current_chunk.get("started_at"), now
            )
        counts[st] += 1
    chunks_done = sum(int(j.get("chunks_done") or 0) for j in jobs.values())
    chunks_total = sum(int(j.get("chunks_total") or 0) for j in jobs.values())
    # Progress bar covers every job currently in the pipeline: queued,
    # running, and completed-but-not-yet-pulled. A completed job stays in the
    # denominator (with all its pages counted done) until pull/ack removes it,
    # so progress is monotonic between pushes/pulls.
    backlog_pages_done = 0
    backlog_pages_total = 0
    active_rates: list[float] = []
    for rec in jobs.values():
        state = rec.get("state")
        if state not in ("queued", "running", "done"):
            continue
        try:
            total_pages = int(rec.get("pages_total") or rec.get("page_count") or 0)
            done_pages = int(rec.get("pages_done") or 0)
        except (TypeError, ValueError):
            continue
        backlog_pages_total += total_pages
        if state == "done":
            backlog_pages_done += total_pages
        else:
            backlog_pages_done += min(done_pages, total_pages) if total_pages else done_pages
        if state == "running":
            try:
                rate = float(rec.get("pages_per_min") or 0)
            except (TypeError, ValueError):
                rate = 0.0
            if rate > 0:
                active_rates.append(rate)
    remaining_pages = max(0, backlog_pages_total - backlog_pages_done)
    combined_rate = sum(active_rates) if active_rates else 0.0
    backlog_eta = (
        remaining_pages / (combined_rate / 60.0) if combined_rate > 0 else None
    )
    result = {
        "root": str(root),
        "generated_at": _now_iso(),
        "gpu": _gpu_status(root),
        "worker": worker,
        "workers": workers,
        "counts": counts,
        "chunks": {"done": chunks_done, "total": chunks_total},
        "backlog": {
            "pages_done": backlog_pages_done,
            "pages_total": backlog_pages_total,
            "pages_remaining": remaining_pages,
            "throughput_pages_per_min": round(combined_rate, 3)
            if combined_rate > 0
            else None,
            "eta_seconds": round(backlog_eta, 1) if backlog_eta is not None else None,
        },
        "jobs": [jobs[k] for k in sorted(jobs)],
    }
    if include_performance:
        merged: list[dict] = []
        seen: set[tuple] = set()
        for rec in _read_performance_records(root):
            sig = (rec.get("job"), rec.get("chunk"), rec.get("finished_at"))
            if sig in seen:
                continue
            seen.add(sig)
            merged.append(rec)
        for key, rec in jobs.items():
            history = rec.get("chunk_history")
            if not isinstance(history, list):
                continue
            job_key = str(rec.get("attachment_key") or key)
            for item in history:
                if not isinstance(item, dict):
                    continue
                perf_rec = _make_performance_record(job_key, item)
                sig = (
                    perf_rec.get("job"),
                    perf_rec.get("chunk"),
                    perf_rec.get("finished_at"),
                )
                if sig in seen:
                    continue
                seen.add(sig)
                merged.append(perf_rec)
        merged.sort(key=lambda item: str(item.get("finished_at") or ""))
        limit = max(1, int(performance_limit))
        result["performance"] = {
            "total_records": len(merged),
            "records": merged[-limit:],
        }
    else:
        # chunk_history can be large for long jobs and is only needed for the
        # optional performance view; keep regular status payloads small/fast.
        for rec in jobs.values():
            rec.pop("chunk_history", None)
    return result

def cmd_status(args: argparse.Namespace) -> int:
    # Keep protocol JSON strictly ASCII: Windows consoles/SSH pipes may use a
    # legacy code page (for example cp1252) that cannot encode characters such
    # as Romanian ţ found in source paths or metadata. JSON \u escapes are
    # decoded transparently by the local json.loads() caller.
    print(
        json.dumps(
            _status_obj(
                Path(args.root),
                include_performance=bool(getattr(args, "performance", False)),
            ),
            ensure_ascii=True,
        )
    )
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    root = Path(args.root)
    _ensure_layout(root)
    wanted = max(1, int(getattr(args, "workers", 1) or 1))
    priority = str(getattr(args, "priority", "below_normal") or "below_normal")
    active = _active_workers(root)
    if len(active) >= wanted:
        print(
            json.dumps(
                {
                    "started": 0,
                    "running": len(active),
                    "workers": [r.get("pid") for r in active],
                }
            )
        )
        return 0
    to_start = wanted - len(active)
    started: list[int] = []
    log_path = root / "logs" / "worker.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(to_start):
        log_fh = open(log_path, "a", encoding="utf-8", buffering=1)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "worker",
            "--root",
            str(root),
            "--priority",
            priority,
        ]
        kwargs = dict(
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            close_fds=True,
        )
        if os.name == "nt":
            base_flags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            breakaway = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB
            try:
                proc = subprocess.Popen(cmd, creationflags=base_flags | breakaway, **kwargs)
            except OSError:
                proc = subprocess.Popen(cmd, creationflags=base_flags, **kwargs)
        else:
            proc = subprocess.Popen(cmd, start_new_session=True, **kwargs)
        log_fh.close()
        started.append(proc.pid)
    time.sleep(0.2)
    active = _active_workers(root)
    print(
        json.dumps(
            {
                "started": len(started),
                "running": len(active),
                "workers": [r.get("pid") for r in active],
                "pids": started,
            }
        )
    )
    return 0

def _remove_key_files(root: Path, key: str, *, all_files: bool) -> list[str]:
    if not _KEY_RE.fullmatch(key):
        raise ValueError(f"invalid attachment key: {key!r}")
    removed: list[str] = []
    candidates = [
        root / "out" / f"{key}.md",
        root / "out" / f"{key}.json",
        root / "out" / f"{key}.assets.zip",
    ]
    if all_files:
        candidates.extend(
            [
                root / "incoming" / f"{key}.pdf",
                root / "incoming" / f"{key}.json",
            ]
        )
    for p in candidates:
        try:
            if p.exists():
                p.unlink()
                removed.append(str(p))
        except OSError:
            pass
    job_dir = root / "jobs" / key
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
        removed.append(str(job_dir))
    return removed


def cmd_ack(args: argparse.Namespace) -> int:
    root = Path(args.root)
    removed = _remove_key_files(root, str(args.key), all_files=False)
    print(json.dumps({"key": args.key, "removed": removed}))
    return 0


def cmd_drop(args: argparse.Namespace) -> int:
    root = Path(args.root)
    removed = _remove_key_files(root, str(args.key), all_files=True)
    print(json.dumps({"key": args.key, "removed": removed}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="shadowshelf remote controller")
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--root", required=True)
    w.add_argument(
        "--priority",
        default="below_normal",
        choices=["normal", "below_normal", "idle"],
    )
    w.set_defaults(func=cmd_worker)
    st = sub.add_parser("start")
    st.add_argument("--root", required=True)
    st.add_argument("--workers", type=int, default=1)
    st.add_argument(
        "--priority",
        default="below_normal",
        choices=["normal", "below_normal", "idle"],
    )
    st.set_defaults(func=cmd_start)
    ss = sub.add_parser("status")
    ss.add_argument("--root", required=True)
    ss.add_argument("--performance", action="store_true")
    ss.set_defaults(func=cmd_status)
    a = sub.add_parser("ack")
    a.add_argument("--root", required=True)
    a.add_argument("--key", required=True)
    a.set_defaults(func=cmd_ack)
    d = sub.add_parser("drop")
    d.add_argument("--root", required=True)
    d.add_argument("--key", required=True)
    d.set_defaults(func=cmd_drop)
    return p


def main(argv: list[str] | None = None) -> int:
    # SSH/Windows pipes often default to a legacy charmap (cp1252). Make
    # console/log output UTF-8 and non-fatal for unusual path characters.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
