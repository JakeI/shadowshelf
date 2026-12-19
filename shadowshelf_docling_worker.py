#!/usr/bin/env python3
"""Persistent local Docling worker and shared conversion helpers for shadowshelf.

The local worker is started as a subprocess by shadowshelf.py. It loads the
Docling standard pipeline (layout, accurate TableFormer tables, Tesseract CLI
OCR with broken-text-layer replacement, CodeFormulaV2 formula enrichment and
heading hierarchy) once, then converts page-range chunks sent as JSON lines on
stdin.

Protocol (one JSON object per line):
  worker -> main: {"type": "ready", "pid": ..., "pipeline": "..."}
  main -> worker: {"id": 1, "pdf": "...", "first": 1, "last": 20, "out": "..."}
  worker -> main: {"type": "result", "id": 1, "ok": true, "chars": ...,
                   "pages": ..., "elapsed": ...}
                 or {"type": "result", "id": 1, "ok": false, "error": "..."}
  main -> worker: {"cmd": "quit"}

All Docling/tqdm/logging output is redirected to stderr so stdout carries only
protocol messages. The worker never accesses the network: HF offline env vars
are set here as well as by the parent.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

PIPELINE_VERSION = "shadowshelf-docling-v3"

_LATEXIT_RE = re.compile(r"<latexit\b[^>]*>.*?</latexit\s*>", re.IGNORECASE | re.DOTALL)


def _is_micro_block(block: str) -> bool:
    """True for a tiny one-token paragraph (used by broken latexit tags)."""
    if "\n" in block or len(block) > 4:
        return False
    s = block.strip()
    if not s:
        # A whitespace-only line can sit inside a character-per-line run.
        return True
    # Markdown structural markers/fences are not characters of a latexit blob.
    if s in ("---", "***", "___", "```"):
        return False
    return not any(ch.isspace() for ch in s)


def clean_docling_markdown(text: str) -> str:
    """Remove invisible LaTeXiT metadata blobs emitted by some PDFs.

    Keynote/LaTeXiT-generated PDFs sometimes carry invisible
    ``<latexit sha1_base64="...">...</latexit>`` text bytes in the page text
    layer. Docling can turn each character into its own paragraph, producing
    hundreds of lines of one character separated by blank lines. Those blobs
    are not document content, so remove them while preserving normal text.
    """
    if not text:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    # Remove invisible/control characters that break grep and LLM reading:
    # zero-width joiners, BOM, soft hyphens, and stray PDF control bytes.
    text = re.sub(r"[\u200b-\u200d\u2060\ufeff\u00ad]", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = _LATEXIT_RE.sub("", text)

    blocks = re.split(r"\n[ \t]*\n", text)
    out: list[str] = []
    i = 0
    while i < len(blocks):
        if _is_micro_block(blocks[i]):
            j = i + 1
            while j < len(blocks) and _is_micro_block(blocks[j]):
                j += 1
            run = blocks[i:j]
            joined = "".join(x.strip() for x in run).lower()
            if len(run) >= 20 and (
                "latexit" in joined
                or "sha1_base64" in joined
                or "base64" in joined
            ):
                i = j
                continue
        out.append(blocks[i].strip("\n"))
        i += 1

    out = [re.sub(r"[ \t]+$", "", block) for block in out]
    result = "\n\n".join(out).strip() + "\n"
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result


_FORMULA_TOKEN_CAP: int | None = 512
_ACTIVE_CHUNK_STATS: dict | None = None
_STATS_LOCK = threading.Lock()


def _new_chunk_stats() -> dict:
    return {
        "formula_elements": 0,
        "code_elements": 0,
        "formula_batches": 0,
        "vlm_batches": 0,
        "vlm_elements": 0,
        "vlm_seconds": 0.0,
        "vlm_tokens": 0,
        "vlm_errors": 0,
        "vlm_stop_reasons": {},
        "code_formula_seconds": 0.0,
    }


def format_duration(seconds: float | int | None) -> str:
    """Compact human duration for worker logs and status output."""
    try:
        s = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return "?"
    if s < 10:
        return f"{s:.1f}s"
    if s < 60:
        return f"{s:.0f}s"
    if s < 3600:
        return f"{int(s // 60)}m {int(s % 60):02d}s"
    if s < 86400:
        return f"{int(s // 3600)}h {int((s % 3600) // 60):02d}m"
    return f"{int(s // 86400)}d {int((s % 86400) // 3600):02d}h"


def _collect_stage_timings(res) -> dict:
    timings = getattr(res, "timings", None) or {}
    stages: dict[str, dict] = {}
    try:
        items = timings.items()
    except Exception:
        return stages
    for key, item in items:
        try:
            times = [float(x) for x in (getattr(item, "times", None) or [])]
        except Exception:
            times = []
        total = sum(times)
        scope = getattr(item, "scope", None)
        scope_s = getattr(scope, "value", None) or (str(scope) if scope is not None else None)
        stages[str(key)] = {
            "scope": scope_s,
            "count": int(getattr(item, "count", len(times)) or len(times)),
            "total_s": round(total, 4),
            "avg_s": round(total / len(times), 4) if times else 0.0,
            "max_s": round(max(times), 4) if times else 0.0,
        }
    return stages


def _collect_gpu_stats() -> dict | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        dev = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev)
        mb = 1024.0 * 1024.0
        return {
            "device": str(getattr(props, "name", "") or ""),
            "total_mb": round(float(props.total_memory) / mb, 1),
            "allocated_mb": round(float(torch.cuda.memory_allocated(dev)) / mb, 1),
            "reserved_mb": round(float(torch.cuda.memory_reserved(dev)) / mb, 1),
            "peak_allocated_mb": round(float(torch.cuda.max_memory_allocated(dev)) / mb, 1),
            "peak_reserved_mb": round(float(torch.cuda.max_memory_reserved(dev)) / mb, 1),
        }
    except Exception:
        return None


def _reset_gpu_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _process_memory_stats() -> dict | None:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                mb = 1024.0 * 1024.0
                return {
                    "working_set_mb": round(float(counters.WorkingSetSize) / mb, 1),
                    "private_mb": round(float(counters.PagefileUsage) / mb, 1),
                }
        except Exception:
            return None
    return None


def format_chunk_perf(perf: dict | None) -> str:
    """One-line performance summary for logs/status."""
    if not perf:
        return ""
    parts: list[str] = []
    pages = int(perf.get("pages") or 0)
    elapsed = float(perf.get("elapsed") or 0)
    if elapsed > 0:
        rate = (pages / (elapsed / 60.0)) if pages else 0.0
        parts.append(f"{pages}p in {format_duration(elapsed)} ({rate:.2f} p/min)")
    stages = perf.get("stages") or {}
    stage_items = sorted(
        (
            (str(k), float((v or {}).get("total_s") or 0))
            for k, v in stages.items()
            if isinstance(v, dict) and float(v.get("total_s") or 0) > 0
        ),
        key=lambda kv: kv[1],
        reverse=True,
    )
    if stage_items:
        parts.append(
            "stages "
            + " ".join(f"{k}={format_duration(v)}" for k, v in stage_items[:6])
        )
    formula = perf.get("formula") or {}
    formula_n = int(formula.get("formula_elements") or 0)
    code_n = int(formula.get("code_elements") or 0)
    elems = formula_n + code_n
    if elems or formula.get("vlm_batches"):
        seg = f"formula {elems} elem"
        if code_n:
            seg += f" (code {code_n})"
        tokens = int(formula.get("vlm_tokens") or 0)
        vsec = float(formula.get("vlm_seconds") or 0)
        if tokens:
            seg += f" {tokens} tok"
        if vsec > 0:
            seg += f" {format_duration(vsec)}"
            if tokens:
                seg += f" {tokens / vsec:.1f} tok/s"
        errors = int(formula.get("vlm_errors") or 0)
        if errors:
            seg += f" err={errors}"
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
    mem = perf.get("memory") or {}
    if mem.get("working_set_mb"):
        parts.append(f"rss={float(mem['working_set_mb']) / 1024:.1f}GB")
    return " | ".join(parts)


def _clamp_generation_tokens(value: int, cap: int | None) -> int:
    """Clamp a model's requested generation length to our configured cap."""
    try:
        tokens = int(value)
    except (TypeError, ValueError):
        tokens = 2048
    if cap is None:
        return max(1, tokens)
    try:
        limit = max(1, int(cap))
    except (TypeError, ValueError):
        return max(1, tokens)
    return max(1, min(tokens, limit))


def _apply_docling_runtime_patches(
    *,
    formula_max_tokens: int | None,
    skip_osd: bool,
    formula_batch_size: int | None = None,
) -> None:
    """Patch Docling runtime behaviour that wastes work or ignores our limits.

    * CodeFormulaVlmModel hardcodes ``max_new_tokens=2048`` when building VLM
      engine inputs, ignoring the configured model spec limit. Clamp it so
      ``formula_max_tokens`` is actually honoured.
    * The Tesseract CLI OCR model runs orientation/script detection (OSD) on
      every OCR rectangle even when explicit languages (eng+deu) are configured
      and the OSD result is not needed. Skip that extra subprocess per region.
    """
    global _FORMULA_TOKEN_CAP
    _FORMULA_TOKEN_CAP = (
        max(1, int(formula_max_tokens)) if formula_max_tokens is not None else None
    )

    try:
        import docling.models.stages.code_formula.code_formula_vlm_model as cfm
    except Exception:
        cfm = None
    if cfm is not None:
        current = getattr(cfm, "VlmEngineInput", None)
        if current is not None and not getattr(current, "_shadowshelf_clamped", False):
            original = current

            def _clamped_vlm_engine_input(*args, **kwargs):
                if "max_new_tokens" in kwargs:
                    kwargs["max_new_tokens"] = _clamp_generation_tokens(
                        kwargs["max_new_tokens"], _FORMULA_TOKEN_CAP
                    )
                return original(*args, **kwargs)

            _clamped_vlm_engine_input._shadowshelf_clamped = True  # type: ignore[attr-defined]
            _clamped_vlm_engine_input._shadowshelf_original = original  # type: ignore[attr-defined]
            cfm.VlmEngineInput = _clamped_vlm_engine_input

        model_cls = getattr(cfm, "CodeFormulaVlmModel", None)
        if model_cls is not None and formula_batch_size is not None:
            model_cls.elements_batch_size = max(1, int(formula_batch_size))
        if model_cls is not None and not getattr(
            model_cls, "_shadowshelf_instrumented", False
        ):
            original_call = model_cls.__call__

            def _instrumented_call(self, doc, element_batch):
                batch = list(element_batch)
                stats = _ACTIVE_CHUNK_STATS
                if stats is not None:
                    formula_n = 0
                    code_n = 0
                    for element in batch:
                        item = getattr(element, "item", element)
                        label = str(getattr(item, "label", "") or "").lower()
                        if "formula" in label:
                            formula_n += 1
                        elif "code" in label:
                            code_n += 1
                    with _STATS_LOCK:
                        stats["formula_elements"] += formula_n
                        stats["code_elements"] += code_n
                        stats["formula_batches"] += 1
                    engine = getattr(self, "engine", None)
                    if engine is not None and not getattr(
                        engine, "_shadowshelf_instrumented", False
                    ):
                        original_predict = engine.predict_batch

                        def _instrumented_predict_batch(input_batch):
                            active = _ACTIVE_CHUNK_STATS
                            if active is None:
                                return original_predict(input_batch)
                            t_vlm = time.monotonic()
                            with _STATS_LOCK:
                                active["vlm_batches"] += 1
                                active["vlm_elements"] += len(input_batch)
                            try:
                                outputs = original_predict(input_batch)
                            except Exception:
                                with _STATS_LOCK:
                                    active["vlm_errors"] += 1
                                raise
                            vlm_seconds = time.monotonic() - t_vlm
                            tokens = 0
                            stops: dict[str, int] = {}
                            errors = 0
                            for out in outputs or []:
                                meta = getattr(out, "metadata", None) or {}
                                try:
                                    tokens += int(meta.get("num_tokens") or 0)
                                except (TypeError, ValueError):
                                    pass
                                stop = str(getattr(out, "stop_reason", "") or "")
                                if stop:
                                    stops[stop] = stops.get(stop, 0) + 1
                                if meta.get("error"):
                                    errors += 1
                            with _STATS_LOCK:
                                active["vlm_seconds"] += vlm_seconds
                                active["vlm_tokens"] += tokens
                                active["vlm_errors"] += errors
                                for key, value in stops.items():
                                    active["vlm_stop_reasons"][key] = (
                                        active["vlm_stop_reasons"].get(key, 0) + value
                                    )
                            return outputs

                        try:
                            engine.predict_batch = _instrumented_predict_batch
                            engine._shadowshelf_instrumented = True
                        except Exception:
                            pass
                t_call = time.monotonic()
                try:
                    outputs = list(original_call(self, doc, batch))
                finally:
                    if stats is not None:
                        with _STATS_LOCK:
                            stats["code_formula_seconds"] += time.monotonic() - t_call
                return iter(outputs)

            _instrumented_call._shadowshelf_original = original_call  # type: ignore[attr-defined]
            model_cls.__call__ = _instrumented_call
            model_cls._shadowshelf_instrumented = True

    if not skip_osd:
        return
    try:
        import pandas as pd
        import docling.models.stages.ocr.tesseract_ocr_cli_model as tmod
    except Exception:
        return
    model_cls = getattr(tmod, "TesseractOcrCliModel", None)
    if model_cls is None or getattr(model_cls, "_shadowshelf_osd_skipped", False):
        return

    def _noop_perform_osd(self, ifilename: str):
        return pd.DataFrame(
            {"key": ["Orientation in degrees"], "value": ["0"]}
        )

    model_cls._perform_osd = _noop_perform_osd
    model_cls._shadowshelf_osd_skipped = True


def _cuda_compute_capability() -> tuple[int, int] | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return int(major), int(minor)
    except Exception:
        return None


def formula_dtype_for_device(
    device: str | None, explicit: str | None = None
) -> str | None:
    """Pick a VLM dtype that matches the GPU generation.

    CodeFormulaV2 asks for bfloat16, but pre-Ampere GPUs (Turing/GTX 16xx/RTX
    20xx) lack native bfloat16 compute and run it much slower. float16 is the
    native 16-bit format there and gives the same model weights/output quality
    while avoiding that slowdown. Newer GPUs keep the model's bfloat16 default.
    """
    if explicit:
        return str(explicit)
    dev = str(device or "").lower()
    if dev in ("cuda", "auto") or dev.startswith("cuda:"):
        cap = _cuda_compute_capability()
        if cap is not None and cap[0] < 8:
            return "float16"
    return None


def build_pipeline_options(
    *,
    threads: int = 4,
    do_ocr: bool = True,
    ocr_lang: str = "eng+deu",
    do_formula: bool = True,
    formula_max_tokens: int = 512,
    formula_dtype: str | None = None,
    formula_batch_size: int | None = None,
    device: str = "cpu",
    batch_size: int = 4,
    tesseract_cmd: str | None = None,
    tessdata_prefix: str | None = None,
    extract_images: bool = True,
):
    """Build Docling PdfPipelineOptions for the local high-quality pipeline."""
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TableFormerMode,
        TableStructureOptions,
        TesseractCliOcrOptions,
    )

    if tessdata_prefix:
        os.environ["TESSDATA_PREFIX"] = str(tessdata_prefix)

    opts = PdfPipelineOptions()
    opts.accelerator_options = AcceleratorOptions(
        num_threads=max(1, int(threads)), device=str(device or "cpu")
    )
    opts.do_ocr = bool(do_ocr)
    if do_ocr:
        langs = [
            x.strip()
            for x in (ocr_lang or "eng+deu").replace("+", ",").split(",")
            if x.strip()
        ]
        ocr_kwargs = dict(
            lang=langs or ["eng", "deu"],
            replace_broken_text_layer=True,
            force_full_page_ocr=False,
        )
        if tesseract_cmd:
            ocr_kwargs["tesseract_cmd"] = str(tesseract_cmd)
        opts.ocr_options = TesseractCliOcrOptions(**ocr_kwargs)
    if formula_batch_size is None:
        dev_str = str(device or "").lower()
        cuda_used = dev_str.startswith("cuda") or (
            dev_str == "auto" and _cuda_compute_capability() is not None
        )
        # A larger formula batch keeps the small VLM fed on CUDA; on CPU keep
        # the upstream default to avoid excess RAM/latency.
        formula_batch_size = 10 if cuda_used else 5
    _apply_docling_runtime_patches(
        formula_max_tokens=max(32, int(formula_max_tokens))
        if do_formula
        else None,
        skip_osd=bool(do_ocr and langs),
        formula_batch_size=max(1, int(formula_batch_size)) if do_formula else None,
    )
    opts.do_table_structure = True
    opts.table_structure_options = TableStructureOptions(
        do_cell_matching=True,
        mode=TableFormerMode.ACCURATE,
    )
    opts.do_formula_enrichment = bool(do_formula)
    if do_formula:
        spec = opts.code_formula_options.model_spec
        spec_update: dict = {"max_new_tokens": max(32, int(formula_max_tokens))}
        fdtype = formula_dtype_for_device(device, formula_dtype)
        if fdtype:
            try:
                from docling.models.inference_engines.vlm import VlmEngineType
            except Exception:
                from docling.models.inference_engines.vlm.base import VlmEngineType
            overrides = dict(spec.engine_overrides)
            key = VlmEngineType.TRANSFORMERS
            cfg = overrides.get(key)
            if cfg is not None:
                extra = dict(cfg.extra_config or {})
                extra["torch_dtype"] = fdtype
                overrides[key] = cfg.model_copy(
                    update={"torch_dtype": fdtype, "extra_config": extra}
                )
                spec_update["engine_overrides"] = overrides
        opts.code_formula_options = opts.code_formula_options.model_copy(
            update={"model_spec": spec.model_copy(update=spec_update)}
        )
    bs = max(1, int(batch_size))
    opts.layout_batch_size = bs
    opts.ocr_batch_size = bs
    opts.table_batch_size = bs
    # Extract figure crops as separate searchable PNG assets (linked from
    # Markdown) instead of embedding large base64 blobs. Page images are not
    # needed.
    opts.generate_page_images = False
    opts.generate_picture_images = bool(extract_images)
    opts.use_reading_order_separators = True
    opts.heading_hierarchy_options.enabled = True
    return opts


def load_converter(
    *,
    threads: int = 4,
    do_ocr: bool = True,
    ocr_lang: str = "eng+deu",
    do_formula: bool = True,
    formula_max_tokens: int = 512,
    formula_dtype: str | None = None,
    formula_batch_size: int | None = None,
    device: str = "cpu",
    batch_size: int = 4,
    tesseract_cmd: str | None = None,
    tessdata_prefix: str | None = None,
    extract_images: bool = True,
):
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat

    opts = build_pipeline_options(
        threads=threads,
        do_ocr=do_ocr,
        ocr_lang=ocr_lang,
        do_formula=do_formula,
        formula_max_tokens=formula_max_tokens,
        formula_dtype=formula_dtype,
        formula_batch_size=formula_batch_size,
        device=device,
        batch_size=batch_size,
        tesseract_cmd=tesseract_cmd,
        tessdata_prefix=tessdata_prefix,
        extract_images=extract_images,
    )
    try:
        from docling.datamodel.settings import settings as docling_settings

        docling_settings.debug.profile_pipeline_timings = True
    except Exception:
        pass
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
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


def _write_image_atomic(img, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}.png")
    try:
        img.save(tmp, format="PNG")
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


def _ocr_figure_text(
    image_path: Path,
    out_txt: Path,
    *,
    lang: str,
    tesseract_cmd: str | None,
    tessdata_prefix: str | None,
) -> str:
    cmd_bin = str(tesseract_cmd or "tesseract")
    out_base = out_txt.with_suffix("")
    env = dict(os.environ)
    if tessdata_prefix:
        env["TESSDATA_PREFIX"] = str(tessdata_prefix)
    cmd = [cmd_bin, str(image_path), str(out_base), "-l", str(lang or "eng+deu")]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
            env=env,
        )
    except Exception:
        try:
            if out_txt.exists():
                out_txt.unlink()
        except OSError:
            pass
        return ""
    text = ""
    if proc.returncode == 0:
        try:
            if out_txt.exists():
                text = out_txt.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200d\u2060\ufeff\u00ad]", "", text)
    text = text.replace("\u00a0", " ").strip()
    if text:
        text = "\n".join(line.rstrip() for line in text.splitlines()).strip() + "\n"
        _write_atomic(out_txt, text)
        return text
    try:
        if out_txt.exists():
            out_txt.unlink()
    except OSError:
        pass
    return ""


def _doc_pictures(doc) -> list:
    try:
        from docling_core.types.doc.document import PictureItem, TrackItem
    except Exception:
        return []
    out = []
    try:
        for item, _ in doc.iterate_items():
            if isinstance(item, (PictureItem, TrackItem)):
                out.append(item)
    except Exception:
        return []
    return out


def _replace_picture_placeholders(
    md: str,
    doc,
    *,
    sentinel: str,
    asset_dir: Path | None,
    asset_rel_prefix: str,
    image_ocr: bool,
    ocr_lang: str,
    tesseract_cmd: str | None,
    tessdata_prefix: str | None,
) -> tuple[str, list[str], int]:
    pictures = _doc_pictures(doc)
    if not pictures:
        return md.replace(sentinel, "<!-- image -->"), [], 0
    asset_files: list[str] = []
    prefix = str(asset_rel_prefix or "assets").strip("/").replace("\\", "/")
    page_seq: dict[int, int] = {}
    figures = 0
    if asset_dir is not None:
        asset_dir.mkdir(parents=True, exist_ok=True)
    for idx, picture in enumerate(pictures):
        prov = picture.prov[0] if getattr(picture, "prov", None) else None
        try:
            page = int(getattr(prov, "page_no", 0) or 0)
        except Exception:
            page = 0
        page_seq[page] = page_seq.get(page, 0) + 1
        figure_id = f"fig-p{page:04d}-{page_seq[page]:03d}"
        img = None
        try:
            img = picture.get_image(doc)
        except Exception:
            img = None
        if asset_dir is None or img is None:
            md = md.replace(sentinel, f"<!-- figure: id={figure_id} page={page} image=unavailable -->", 1)
            continue
        png_path = asset_dir / f"{figure_id}.png"
        _write_image_atomic(img, png_path)
        asset_files.append(png_path.name)
        ocr_name = f"{figure_id}.txt"
        ocr_path = asset_dir / ocr_name
        ocr_text = ""
        if image_ocr:
            ocr_text = _ocr_figure_text(
                png_path,
                ocr_path,
                lang=ocr_lang,
                tesseract_cmd=tesseract_cmd,
                tessdata_prefix=tessdata_prefix,
            )
        else:
            try:
                if ocr_path.exists():
                    ocr_path.unlink()
            except OSError:
                pass
        if ocr_text:
            asset_files.append(ocr_name)
        figures += 1
        alt = f"Figure p. {page}" if page > 0 else "Figure"
        meta = (
            f"<!-- figure: id={figure_id} page={page} image={png_path.name} "
            f"ocr={ocr_name if ocr_text else 'none'} -->"
        )
        block = f"![{alt}]({prefix}/{png_path.name})\n{meta}"
        md = md.replace(sentinel, block, 1)
    # Any placeholder left over (e.g. its image could not be retrieved) stays
    # a simple Markdown comment rather than a sentinel.
    md = md.replace(sentinel, "<!-- image -->")
    return md, sorted(set(asset_files)), figures


def convert_chunk(converter, req: dict) -> dict:
    from docling.datamodel.base_models import ConversionStatus

    global _ACTIVE_CHUNK_STATS
    stats = _new_chunk_stats()
    with _STATS_LOCK:
        _ACTIVE_CHUNK_STATS = stats
    _reset_gpu_peak()

    first = int(req.get("first") or 1)
    last = int(req.get("last") or 0)
    pdf = str(req["pdf"])
    out = Path(req["out"])
    asset_dir = Path(req["asset_dir"]) if req.get("asset_dir") else None
    asset_rel_prefix = str(req.get("asset_rel_prefix") or "assets")
    image_ocr = bool(req.get("image_ocr", True))
    ocr_lang = str(req.get("ocr_lang") or "eng+deu")
    tesseract_cmd = req.get("tesseract_cmd") or None
    tessdata_prefix = req.get("tessdata_prefix") or None
    t0 = time.monotonic()
    kwargs = {}
    if first > 1 or last >= first:
        kwargs["page_range"] = (first, last if last >= first else first)
    try:
        res = converter.convert(pdf, raises_on_error=False, **kwargs)
    except Exception:
        with _STATS_LOCK:
            _ACTIVE_CHUNK_STATS = None
        raise
    t_convert_end = time.monotonic()
    status = getattr(res, "status", None)
    if status is not None:
        try:
            if status == ConversionStatus.FAILURE or status == ConversionStatus.SKIPPED:
                raise RuntimeError(f"docling conversion status {status}")
        except AttributeError:
            pass
        if "FAIL" in str(status).upper():
            raise RuntimeError(f"docling conversion status {status}")
    stages = _collect_stage_timings(res)
    with _STATS_LOCK:
        formula = {
            **stats,
            "vlm_stop_reasons": dict(stats.get("vlm_stop_reasons") or {}),
        }
        _ACTIVE_CHUNK_STATS = None
    formula["vlm_seconds"] = round(float(formula.get("vlm_seconds") or 0), 3)
    formula["code_formula_seconds"] = round(
        float(formula.get("code_formula_seconds") or 0), 3
    )
    formula["tokens_per_s"] = (
        round(float(formula["vlm_tokens"]) / float(formula["vlm_seconds"]), 2)
        if float(formula["vlm_seconds"]) > 0
        else 0.0
    )
    doc = res.document
    sentinel = "<<<SHADOWSHELF_IMAGE_PLACEHOLDER>>>"
    md = doc.export_to_markdown(
        image_mode="placeholder",
        image_placeholder=sentinel,
        page_break_placeholder="<!-- page break -->",
    )
    if not isinstance(md, str):
        md = str(md or "")
    md, assets, figures = _replace_picture_placeholders(
        md,
        doc,
        sentinel=sentinel,
        asset_dir=asset_dir,
        asset_rel_prefix=asset_rel_prefix,
        image_ocr=image_ocr,
        ocr_lang=ocr_lang,
        tesseract_cmd=tesseract_cmd,
        tessdata_prefix=tessdata_prefix,
    )
    md = clean_docling_markdown(md)
    _write_atomic(out, md)
    manifest_path = out.with_suffix(".assets.json")
    _write_atomic(
        manifest_path,
        json.dumps({"files": assets, "figures": figures}, sort_keys=True, indent=2) + "\n",
    )
    elapsed = time.monotonic() - t0
    pages = len(getattr(doc, "pages", []) or [])
    gpu = _collect_gpu_stats()
    memory = _process_memory_stats()
    perf = {
        "elapsed": round(elapsed, 3),
        "pages": pages,
        "pages_per_min": round(pages / (elapsed / 60.0), 3) if elapsed > 0 else 0.0,
        "convert_seconds": round(t_convert_end - t0, 3),
        "postprocess_seconds": round(elapsed - (t_convert_end - t0), 3),
        "stages": stages,
        "formula": formula,
        "gpu": gpu,
        "memory": memory,
    }
    return {
        "ok": True,
        "chars": len(md),
        "pages": pages,
        "status": str(status) if status is not None else None,
        "assets": assets,
        "figures": figures,
        "elapsed": elapsed,
        "perf": perf,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="shadowshelf Docling worker")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ocr-lang", default="eng+deu")
    parser.add_argument("--formula-max-tokens", type=int, default=512)
    parser.add_argument("--formula-dtype", default=None)
    parser.add_argument("--formula-batch", type=int, default=None)
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--no-formula", action="store_true")
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args(argv)

    # Enforce local-only model loading.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    # Transformers 5 opts into downloading optimized hub kernels (for example
    # kernels-community/activation) on CUDA. Offline workers do not have those
    # cached, so use built-in PyTorch implementations instead.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

    # Reserve original stdout for the protocol and send everything else to stderr.
    protocol_fd = os.dup(1)
    protocol = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(obj: dict) -> None:
        protocol.write(json.dumps(obj, ensure_ascii=False) + "\n")
        protocol.flush()

    try:
        converter = load_converter(
            threads=args.threads,
            do_ocr=not args.no_ocr,
            ocr_lang=args.ocr_lang,
            do_formula=not args.no_formula,
            formula_max_tokens=args.formula_max_tokens,
            formula_dtype=args.formula_dtype,
            formula_batch_size=args.formula_batch,
            extract_images=not args.no_images,
        )
        send({"type": "ready", "pid": os.getpid(), "pipeline": PIPELINE_VERSION})
    except Exception as exc:
        send(
            {
                "type": "fatal",
                "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}",
            }
        )
        return 1

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            send({"type": "result", "id": None, "ok": False, "error": f"bad request: {exc}"})
            continue
        if req.get("cmd") == "quit":
            break
        req_id = req.get("id")
        try:
            result = convert_chunk(converter, req)
            result.update({"type": "result", "id": req_id})
            send(result)
        except Exception as exc:
            send(
                {
                    "type": "result",
                    "id": req_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=10)}",
                }
            )
    try:
        protocol.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
