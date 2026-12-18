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
    *, formula_max_tokens: int | None, skip_osd: bool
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


def build_pipeline_options(
    *,
    threads: int = 4,
    do_ocr: bool = True,
    ocr_lang: str = "eng+deu",
    do_formula: bool = True,
    formula_max_tokens: int = 512,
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
    _apply_docling_runtime_patches(
        formula_max_tokens=max(32, int(formula_max_tokens))
        if do_formula
        else None,
        skip_osd=bool(do_ocr and langs),
    )
    opts.do_table_structure = True
    opts.table_structure_options = TableStructureOptions(
        do_cell_matching=True,
        mode=TableFormerMode.ACCURATE,
    )
    opts.do_formula_enrichment = bool(do_formula)
    if do_formula:
        opts.code_formula_options = opts.code_formula_options.model_copy(
            update={
                "model_spec": opts.code_formula_options.model_spec.model_copy(
                    update={"max_new_tokens": max(32, int(formula_max_tokens))}
                )
            }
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
        device=device,
        batch_size=batch_size,
        tesseract_cmd=tesseract_cmd,
        tessdata_prefix=tessdata_prefix,
        extract_images=extract_images,
    )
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
    res = converter.convert(pdf, raises_on_error=False, **kwargs)
    status = getattr(res, "status", None)
    if status is not None:
        try:
            if status == ConversionStatus.FAILURE or status == ConversionStatus.SKIPPED:
                raise RuntimeError(f"docling conversion status {status}")
        except AttributeError:
            pass
        if "FAIL" in str(status).upper():
            raise RuntimeError(f"docling conversion status {status}")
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
    return {
        "ok": True,
        "chars": len(md),
        "pages": len(getattr(doc, "pages", []) or []),
        "status": str(status) if status is not None else None,
        "assets": assets,
        "figures": figures,
        "elapsed": time.monotonic() - t0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="shadowshelf Docling worker")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ocr-lang", default="eng+deu")
    parser.add_argument("--formula-max-tokens", type=int, default=512)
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
