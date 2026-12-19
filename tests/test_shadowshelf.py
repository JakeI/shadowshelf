import argparse
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import shadowshelf  # noqa: E402
import shadowshelf_docling_worker  # noqa: E402
import shadowshelf_remote  # noqa: E402


class MetadataTests(unittest.TestCase):
    def _record(self, item_id=1, key="ABCD1234", ckey="", title="A Title"):
        return {
            "item_id": item_id,
            "key": key,
            "citekey": "zotero-abcd1234",
            "type": "journalArticle",
            "item_type_id": 1,
            "fields": {
                "title": title,
                "date": "2020-05-01",
                "publicationTitle": "Journal of Tests",
                "DOI": "10.1000/test",
                "citationKey": ckey,
            },
            "creators": [
                {"type": "author", "first": "Ada", "last": "Lovelace"},
                {"type": "author", "first": "", "last": "Example Organization"},
            ],
            "tags": ["tag-b", "tag-a"],
            "collections": [],
        }

    def test_citekeys_fallback_and_case_insensitive_dedupe(self):
        records = {
            1: {"item_id": 1, "key": "AAAA1111", "fields": {"citationKey": "Smith20"}},
            2: {"item_id": 2, "key": "BBBB2222", "fields": {"citationKey": "smith20"}},
            3: {"item_id": 3, "key": "CCCC3333", "fields": {}},
        }
        shadowshelf._assign_citekeys(records)
        self.assertEqual(records[1]["citekey"], "Smith20")
        self.assertEqual(records[2]["citekey"], "smith20-bbbb2222")
        self.assertEqual(records[3]["citekey"], "zotero-cccc3333")

    def test_output_paths_suffix_extra_pdfs(self):
        rec = self._record()
        attachments = [
            {
                "item_id": 10,
                "attachment_key": "ATTACH01",
                "record_item_id": 1,
                "record": rec,
            },
            {
                "item_id": 11,
                "attachment_key": "ATTACH02",
                "record_item_id": 1,
                "record": rec,
            },
        ]
        shadowshelf._assign_output_paths(attachments)
        self.assertEqual(attachments[0]["output_rel"], "zotero/zotero-abcd1234.md")
        self.assertEqual(
            attachments[1]["output_rel"], "zotero/zotero-abcd1234-ATTACH02.md"
        )

    def test_compose_markdown_frontmatter_and_strip_body(self):
        meta = {
            "title": "A Title",
            "citekey": "lovelace20",
            "authors": ["Lovelace, Ada"],
            "year": "2020",
        }
        out = shadowshelf._compose_markdown(meta, "Body text\n", "engine-1")
        self.assertTrue(out.startswith("---\n"))
        self.assertIn('title: "A Title"\n', out)
        self.assertIn('  - "Lovelace, Ada"\n', out)
        self.assertIn('md_engine: "docling-standard"\n', out)
        self.assertIn('md_engine_version: "engine-1"\n', out)
        self.assertIn('generator: "shadowshelf"\n', out)
        self.assertTrue(out.endswith("---\n\nBody text\n"))
        self.assertEqual(shadowshelf._markdown_body(out), "Body text\n")

    def test_bibtex_entry(self):
        rec = self._record()
        rec["citekey"] = "lovelace20"
        entry = shadowshelf._bib_entry_for_record(rec, "zotero/lovelace20.md")
        self.assertTrue(entry.startswith("@article{lovelace20,\n"))
        self.assertIn("title = {A Title}", entry)
        self.assertIn("author = {Lovelace, Ada and Example Organization}", entry)
        self.assertIn("journal = {Journal of Tests}", entry)
        self.assertIn("year = {2020}", entry)
        self.assertIn("keywords = {tag-a, tag-b}", entry)
        self.assertIn("file = {zotero/lovelace20.md}", entry)

    def test_atomic_write_and_write_if_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sub" / "file.txt"
            shadowshelf._atomic_write_text(p, "hello\n")
            self.assertEqual(p.read_text(), "hello\n")
            self.assertFalse(shadowshelf._write_if_changed(p, "hello\n"))
            self.assertTrue(shadowshelf._write_if_changed(p, "changed\n"))
            self.assertFalse(shadowshelf._write_if_changed(p, "changed\n"))
            self.assertEqual(p.read_text(), "changed\n")


class StateAndChunkTests(unittest.TestCase):
    def _args(self):
        return argparse.Namespace(
            no_ocr=False,
            ocr_lang="eng+deu",
            no_formula=False,
            formula_max_tokens=512,
            chunk_pages=20,
        )

    def test_engine_fingerprint_changes_with_options(self):
        a = self._args()
        base = shadowshelf._engine_fingerprint(a)
        self.assertIn(shadowshelf.PIPELINE_VERSION, base)
        self.assertIn("formula_max_tokens=512", base)
        a.formula_max_tokens = 256
        self.assertNotEqual(base, shadowshelf._engine_fingerprint(a))
        b = self._args()
        b.no_ocr = True
        self.assertNotEqual(base, shadowshelf._engine_fingerprint(b))
        c = self._args()
        c.chunk_pages = 10
        self.assertNotEqual(base, shadowshelf._engine_fingerprint(c))

    def test_chunk_ranges(self):
        self.assertEqual(shadowshelf._chunk_ranges(0, 20), [(1, 0)])
        self.assertEqual(
            shadowshelf._chunk_ranges(45, 20), [(1, 20), (21, 40), (41, 45)]
        )
        self.assertEqual(shadowshelf._chunk_ranges(20, 20), [(1, 20)])
        self.assertEqual(shadowshelf._chunk_ranges(1, 20), [(1, 1)])

    def test_state_schema_and_upsert(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            con = shadowshelf._state_connect(state_dir)
            row = {
                "attachment_key": "ATTACH01",
                "parent_key": "PARENT",
                "item_key": "PARENT",
                "source_path": "/tmp/x.pdf",
                "source_size": 10,
                "source_mtime_ns": 20,
                "engine_version": "eng",
                "status": "in_progress",
                "error": None,
                "output_rel": "zotero/x.md",
                "metadata_hash": "hash",
                "page_count": 5,
                "ocr": "docling-standard+tesseract",
                "duration": 1.5,
                "chunks_done": 1,
                "chunks_total": 3,
                "updated_at": "now",
            }
            shadowshelf._state_upsert(con, row)
            con.commit()
            got = shadowshelf._state_docs(con)["ATTACH01"]
            self.assertEqual(got["chunks_done"], 1)
            self.assertEqual(got["chunks_total"], 3)
            self.assertEqual(got["status"], "in_progress")
            schema = con.execute(
                "SELECT value FROM meta WHERE key='schema_version'"
            ).fetchone()[0]
            self.assertEqual(schema, "2")
            con.close()

    def test_prepare_chunks_resume_and_invalidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            kwargs = dict(
                source_path="/tmp/doc.pdf",
                source_size=123,
                source_mtime_ns=456,
                engine_version="e1",
                page_count=45,
                chunk_pages=20,
                force=False,
            )
            chunk_dir, paths, missing = shadowshelf._prepare_chunks(
                state_dir, "KEY", **kwargs
            )
            self.assertEqual(len(paths), 3)
            self.assertEqual(len(missing), 3)
            self.assertTrue((chunk_dir / "chunk-meta.json").exists())
            # Simulate two finished chunks including empty asset manifests.
            paths[0].write_text("chunk zero\n")
            paths[0].with_suffix(".assets.json").write_text('{"files":[],"figures":0}\n')
            paths[1].write_text("chunk one\n")
            paths[1].with_suffix(".assets.json").write_text('{"files":[],"figures":0}\n')
            _, paths2, missing2 = shadowshelf._prepare_chunks(
                state_dir, "KEY", **kwargs
            )
            self.assertEqual(len(missing2), 1)
            self.assertEqual(missing2[0][0], 2)
            self.assertEqual(missing2[0][1], 41)
            # Source change resets the cache.
            changed = dict(kwargs, source_size=999)
            _, paths3, missing3 = shadowshelf._prepare_chunks(
                state_dir, "KEY", **changed
            )
            self.assertEqual(len(missing3), 3)
            self.assertFalse(paths3[0].exists())
            # Force resets even if metadata matches.
            paths3[0].write_text("x\n")
            paths3[0].with_suffix(".assets.json").write_text('{"files":[],"figures":0}\n')
            _, _, missing4 = shadowshelf._prepare_chunks(
                state_dir, "KEY", **dict(changed, force=True)
            )
            self.assertEqual(len(missing4), 3)


class DoclingWorkerOptionsTests(unittest.TestCase):

    def test_clean_docling_markdown_removes_latexit_artifact(self):
        blob = '<latexit sha1_base64="YWJjZGVmZ2hpamtsbW5vcA==">xyz</latexit>'
        micro_run = "\n\n".join(list(blob))
        text = f"# Title\n\nReal paragraph.\n\n{micro_run}\n\nNext paragraph.\n"
        cleaned = shadowshelf_docling_worker.clean_docling_markdown(text)
        self.assertIn("# Title", cleaned)
        self.assertIn("Real paragraph.", cleaned)
        self.assertIn("Next paragraph.", cleaned)
        self.assertNotIn("latexit", cleaned.lower())
        self.assertNotIn("sha1_base64", cleaned.lower())
        self.assertLess(len(cleaned.splitlines()), 10)

    def test_clean_docling_markdown_removes_inline_latexit_tag(self):
        text = 'Before <latexit sha1_base64="abc">content</latexit> after.\n\nSecond.\n'
        cleaned = shadowshelf_docling_worker.clean_docling_markdown(text)
        self.assertEqual(cleaned, "Before  after.\n\nSecond.\n")

    def test_clean_docling_markdown_normalizes_invisible_and_control_chars(self):
        text = "zero\u200bwidth\u00adsoft\u00a0space\x0c page  \n\n\n\nNext\x07.\n"
        cleaned = shadowshelf_docling_worker.clean_docling_markdown(text)
        self.assertEqual(cleaned, "zerowidthsoft space page\n\nNext.\n")

    def test_pipeline_options_are_local_high_quality(self):
        opts = shadowshelf_docling_worker.build_pipeline_options(
            threads=2, formula_max_tokens=256
        )
        self.assertTrue(opts.do_ocr)
        self.assertEqual(opts.ocr_options.lang, ["eng", "deu"])
        self.assertTrue(opts.ocr_options.replace_broken_text_layer)
        self.assertTrue(opts.do_table_structure)
        self.assertEqual(str(opts.table_structure_options.mode), "TableFormerMode.ACCURATE")
        self.assertTrue(opts.do_formula_enrichment)
        self.assertEqual(opts.code_formula_options.model_spec.max_new_tokens, 256)
        self.assertFalse(opts.generate_page_images)
        self.assertTrue(opts.generate_picture_images)
        self.assertTrue(opts.heading_hierarchy_options.enabled)
        opts_no_images = shadowshelf_docling_worker.build_pipeline_options(
            threads=2, extract_images=False
        )
        self.assertFalse(opts_no_images.generate_picture_images)

    def test_formula_dtype_uses_float16_before_ampere(self):
        dw = shadowshelf_docling_worker
        from docling.models.inference_engines.vlm import VlmEngineType

        from docling.models.stages.code_formula import code_formula_vlm_model as cfm

        with mock.patch.object(dw, "_cuda_compute_capability", return_value=(7, 5)):
            self.assertEqual(dw.formula_dtype_for_device("cuda"), "float16")
            self.assertIsNone(dw.formula_dtype_for_device("cpu"))
            opts = dw.build_pipeline_options(
                threads=2,
                formula_max_tokens=256,
                formula_dtype="float16",
                device="cpu",
            )
            cfg = opts.code_formula_options.model_spec.engine_overrides[
                VlmEngineType.TRANSFORMERS
            ]
            self.assertEqual(cfg.torch_dtype, "float16")
            self.assertEqual(cfg.extra_config.get("torch_dtype"), "float16")
            self.assertEqual(opts.code_formula_options.model_spec.max_new_tokens, 256)
            self.assertEqual(cfm.CodeFormulaVlmModel.elements_batch_size, 5)
            dw.build_pipeline_options(threads=2, device="cuda")
            self.assertEqual(cfm.CodeFormulaVlmModel.elements_batch_size, 10)
            self.assertEqual(
                dw.build_pipeline_options(
                    threads=2, device="cuda", formula_batch_size=12
                ).code_formula_options.model_spec.engine_overrides[
                    VlmEngineType.TRANSFORMERS
                ].torch_dtype,
                "float16",
            )
            self.assertEqual(cfm.CodeFormulaVlmModel.elements_batch_size, 12)
            cfm.CodeFormulaVlmModel.elements_batch_size = 5
        with mock.patch.object(dw, "_cuda_compute_capability", return_value=(8, 6)):
            self.assertIsNone(dw.formula_dtype_for_device("cuda"))
        self.assertIsNone(dw.formula_dtype_for_device("cpu"))
        self.assertEqual(dw.formula_dtype_for_device("cpu", "bfloat16"), "bfloat16")

    def test_formula_token_cap_and_osd_skip_patches_are_applied(self):
        dw = shadowshelf_docling_worker
        self.assertEqual(dw._clamp_generation_tokens(2048, 256), 256)
        self.assertEqual(dw._clamp_generation_tokens(64, 256), 64)
        self.assertEqual(dw._clamp_generation_tokens(2048, None), 2048)
        opts = dw.build_pipeline_options(
            threads=1,
            do_ocr=True,
            ocr_lang="eng+deu",
            do_formula=True,
            formula_max_tokens=256,
            device="cpu",
        )
        self.assertTrue(opts.do_ocr)
        from docling.models.stages.code_formula import code_formula_vlm_model as cfm
        from docling.models.stages.ocr import tesseract_ocr_cli_model as tmod
        from PIL import Image

        clamped = cfm.VlmEngineInput(
            image=Image.new("RGB", (8, 8), (255, 255, 255)),
            prompt="test",
            max_new_tokens=2048,
        )
        self.assertEqual(clamped.max_new_tokens, 256)
        df = tmod.TesseractOcrCliModel._perform_osd(object(), "does-not-exist.png")
        orientation = tmod._parse_orientation(df)
        self.assertEqual(orientation, 0)

    def test_chunk_perf_timings_and_formatting(self):
        dw = shadowshelf_docling_worker

        class Scope:
            value = "page"

        class Timing:
            scope = Scope()
            count = 2
            times = [1.0, 2.0]

        class Res:
            timings = {"layout": Timing()}

        stages = dw._collect_stage_timings(Res())
        self.assertEqual(stages["layout"]["scope"], "page")
        self.assertEqual(stages["layout"]["count"], 2)
        self.assertAlmostEqual(stages["layout"]["total_s"], 3.0)
        self.assertAlmostEqual(stages["layout"]["avg_s"], 1.5)
        self.assertAlmostEqual(stages["layout"]["max_s"], 2.0)
        perf = {
            "elapsed": 120.0,
            "pages": 20,
            "pages_per_min": 10.0,
            "convert_seconds": 100.0,
            "postprocess_seconds": 20.0,
            "stages": stages,
            "formula": {
                "formula_elements": 3,
                "code_elements": 0,
                "vlm_batches": 1,
                "vlm_tokens": 600,
                "vlm_seconds": 30.0,
                "vlm_errors": 0,
                "vlm_stop_reasons": {"max_length": 1},
            },
            "gpu": {
                "total_mb": 6144.0,
                "reserved_mb": 3072.0,
                "peak_reserved_mb": 3584.0,
            },
            "memory": {"working_set_mb": 10240.0},
        }
        text = dw.format_chunk_perf(perf)
        self.assertIn("20p in 2m 00s", text)
        self.assertIn("10.00 p/min", text)
        self.assertIn("layout=3.0s", text)
        self.assertIn("3 elem", text)
        self.assertIn("20.0 tok/s", text)
        self.assertIn("peak=3.50/6.00GB", text)
        self.assertIn("rss=10.0GB", text)
        self.assertEqual(dw.format_duration(45), "45s")
        self.assertEqual(dw.format_duration(3661), "1h 01m")
        status_text = shadowshelf._format_status_perf(perf)
        self.assertIn("doc=1m 40s post=20s", status_text)
        self.assertIn("formula 3 elem", status_text)
        self.assertIn("vram reserved=3.00GB", status_text)


class ImageAssetTests(unittest.TestCase):
    def test_replace_placeholders_writes_png_links_and_metadata(self):
        from PIL import Image

        class Prov:
            page_no = 4

        class Pic:
            prov = [Prov()]

            def get_image(self, doc):
                return Image.new("RGB", (20, 10), (255, 0, 0))

        with tempfile.TemporaryDirectory() as tmp:
            asset_dir = Path(tmp) / "chunk.assets"
            md = "A\n\n<<<SHADOWSHELF_IMAGE_PLACEHOLDER>>>\n\nB\n"
            with mock.patch.object(
                shadowshelf_docling_worker,
                "_doc_pictures",
                return_value=[Pic()],
            ):
                out, files, figures = (
                    shadowshelf_docling_worker._replace_picture_placeholders(
                        md,
                        object(),
                        sentinel="<<<SHADOWSHELF_IMAGE_PLACEHOLDER>>>",
                        asset_dir=asset_dir,
                        asset_rel_prefix="assets/dyson04",
                        image_ocr=False,
                        ocr_lang="eng+deu",
                        tesseract_cmd=None,
                        tessdata_prefix=None,
                    )
                )
            self.assertEqual(figures, 1)
            self.assertEqual(files, ["fig-p0004-001.png"])
            self.assertTrue((asset_dir / "fig-p0004-001.png").exists())
            self.assertIn("![Figure p. 4](assets/dyson04/fig-p0004-001.png)", out)
            self.assertIn("<!-- figure: id=fig-p0004-001 page=4", out)
            self.assertIn("ocr=none", out)
            self.assertNotIn("<<<SHADOWSHELF", out)

    def test_chunk_asset_manifest_validation_and_assembly_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunk = root / "chunk-00000.md"
            chunk.write_text("body\n")
            chunk.with_suffix(".assets.json").write_text(
                '{"files":["fig-p0001-001.png"],"figures":1}\n'
            )
            adir = root / "chunk-00000.assets"
            adir.mkdir()
            (adir / "fig-p0001-001.png").write_bytes(b"png")
            self.assertTrue(shadowshelf._validate_chunk_files(chunk))
            final = root / "assets" / "citekey"
            n = shadowshelf._assemble_chunk_assets([chunk], final)
            self.assertEqual(n, 1)
            self.assertEqual((final / "fig-p0001-001.png").read_bytes(), b"png")
            # Missing asset invalidates the cached chunk.
            (adir / "fig-p0001-001.png").unlink()
            self.assertFalse(shadowshelf._validate_chunk_files(chunk))
            # Unrelated user assets are not deleted by orphan cleanup.
            asset_root = root / "assets"
            (asset_root / "keepme").mkdir()
            (asset_root / "keepme" / "notes.md").write_text("keep")
            (asset_root / "orphan").mkdir()
            (asset_root / "orphan" / "fig-p0001-001.png").write_bytes(b"x")
            shadowshelf._cleanup_orphan_assets(asset_root, {"citekey"})
            self.assertFalse((asset_root / "orphan").exists())
            self.assertTrue((asset_root / "keepme" / "notes.md").exists())

    def test_extract_assets_zip_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "bad.zip"
            with zipfile.ZipFile(bad, "w") as zf:
                zf.writestr("../evil.png", "x")
            with self.assertRaises(RuntimeError):
                shadowshelf._extract_assets_zip(bad, root / "out")
            good = root / "good.zip"
            with zipfile.ZipFile(good, "w") as zf:
                zf.writestr("fig-p0001-001.png", b"png")
                zf.writestr("fig-p0001-001.txt", b"text")
            names = shadowshelf._extract_assets_zip(good, root / "goodout")
            self.assertEqual(names, ["fig-p0001-001.png", "fig-p0001-001.txt"])


class ConfigAndRemoteTests(unittest.TestCase):
    def test_yaml_config_merges_defaults_and_resolves_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "custom.yml"
            cfg.write_text(
                "paths:\n"
                f"  root_dir: {root / 'mirror'}\n"
                f"  data_dir: {root / 'mirror' / 'data'}\n"
                f"  state_dir: {root / 'mirror' / 'state'}\n"
                "pipeline:\n"
                "  chunk_pages: 10\n"
                "remote:\n"
                "  root: C:/tmp/shadowshelf\n"
                "  device: cpu\n",
                encoding="utf-8",
            )
            chosen, loaded = shadowshelf._load_config(str(cfg))
            self.assertEqual(chosen, cfg)
            self.assertEqual(loaded["pipeline"]["chunk_pages"], 10)
            self.assertEqual(loaded["pipeline"]["ocr_lang"], "eng+deu")
            self.assertEqual(loaded["remote"]["root"], "C:/tmp/shadowshelf")
            args = shadowshelf.build_parser().parse_args(
                ["status", "--config", str(cfg)]
            )
            shadowshelf._resolve_runtime(args)
            self.assertEqual(args.output_dir, str(root / "mirror" / "data"))
            self.assertEqual(args.state_dir, str(root / "mirror" / "state"))
            self.assertEqual(args.remote_root, "C:/tmp/shadowshelf")
            self.assertEqual(args.remote_device, "cpu")
            self.assertEqual(args.chunk_pages, 10)

    def test_remote_status_and_ack_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            for name in ("incoming", "jobs", "out"):
                (root / name).mkdir(parents=True)
            manifest = {
                "attachment_key": "QUEUED1",
                "page_count": 45,
                "pipeline": {"chunk_pages": 20},
                "engine_version": "eng",
            }
            (root / "incoming" / "QUEUED1.json").write_text(
                '{"attachment_key":"QUEUED1","page_count":45,'
                '"pipeline":{"chunk_pages":20},"engine_version":"eng"}',
                encoding="utf-8",
            )
            (root / "incoming" / "QUEUED1.pdf").write_bytes(b"%PDF")
            (root / "out" / "DONE1.md").write_text("body\n", encoding="utf-8")
            (root / "out" / "DONE1.json").write_text(
                '{"attachment_key":"DONE1","state":"done"}', encoding="utf-8"
            )
            (root / "out" / "DONE1.assets.zip").write_bytes(b"zip")
            status = shadowshelf_remote._status_obj(root)
            self.assertEqual(status["counts"]["queued"], 1)
            self.assertEqual(status["counts"]["done"], 1)
            self.assertEqual(status["chunks"]["total"], 3)
            removed = shadowshelf_remote._remove_key_files(
                root, "DONE1", all_files=False
            )
            self.assertTrue(any(path.endswith("DONE1.md") for path in removed))
            self.assertTrue(any(path.endswith("DONE1.assets.zip") for path in removed))
            self.assertFalse((root / "out" / "DONE1.md").exists())
            self.assertFalse((root / "out" / "DONE1.json").exists())
            self.assertFalse((root / "out" / "DONE1.assets.zip").exists())
            self.assertTrue((root / "incoming" / "QUEUED1.pdf").exists())
            # Active worker status files are discovered and stale records removed.
            import os as _os
            wdir = root / "workers"
            wdir.mkdir()
            (wdir / f"{_os.getpid()}.json").write_text(
                '{"pid": %d, "state": "running", "priority": "below_normal", "current_key": "QUEUED1"}' % _os.getpid()
            )
            (wdir / "99999999.json").write_text('{"pid": 99999999, "state": "running"}')
            st2 = shadowshelf_remote._status_obj(root)
            self.assertEqual(len(st2["workers"]), 1)
            self.assertEqual(st2["worker"]["current_key"], "QUEUED1")
            self.assertFalse((wdir / "99999999.json").exists())

    def test_remote_status_marks_stale_running_jobs_queued(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            (root / "incoming" / "JOB1.json").write_text(
                '{"attachment_key":"JOB1","page_count":25,"pipeline":{"chunk_pages":20}}',
                encoding="utf-8",
            )
            (root / "jobs" / "JOB1").mkdir(parents=True)
            (root / "jobs" / "JOB1" / "status.json").write_text(
                '{"attachment_key":"JOB1","state":"running","chunks_done":1,'
                '"chunks_total":2,"worker_pid":99999999}',
                encoding="utf-8",
            )
            status = shadowshelf_remote._status_obj(root)
            self.assertEqual(status["counts"]["queued"], 1)
            self.assertEqual(status["counts"]["running"], 0)
            job = [j for j in status["jobs"] if j["attachment_key"] == "JOB1"][0]
            self.assertEqual(job["state"], "queued")
            self.assertTrue(job.get("stale"))

    def test_remote_status_reports_gpu_progress_and_backlog(self):
        import json as _json
        import os as _os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            pid = _os.getpid()
            now = shadowshelf_remote._now_iso()
            manifest = {
                "attachment_key": "LIVE1",
                "page_count": 40,
                "pipeline": {"chunk_pages": 20},
                "engine_version": "eng",
            }
            (root / "incoming" / "LIVE1.json").write_text(
                _json.dumps(manifest), encoding="utf-8"
            )
            current_chunk = {
                "index": 1,
                "number": 2,
                "total": 2,
                "first": 21,
                "last": 40,
                "pages": 20,
                "started_at": now,
            }
            perf = {
                "elapsed": 300.0,
                "pages": 20,
                "pages_per_min": 4.0,
                "stages": {
                    "doc_enrich": {
                        "scope": "document",
                        "count": 1,
                        "total_s": 250.0,
                        "avg_s": 250.0,
                        "max_s": 250.0,
                    }
                },
                "formula": {
                    "formula_elements": 2,
                    "vlm_tokens": 1000,
                    "vlm_seconds": 200.0,
                    "vlm_errors": 0,
                    "vlm_stop_reasons": {},
                },
                "gpu": {
                    "total_mb": 6144.0,
                    "reserved_mb": 3072.0,
                    "peak_reserved_mb": 3584.0,
                },
            }
            job_status = {
                "attachment_key": "LIVE1",
                "state": "running",
                "worker_pid": pid,
                "chunks_done": 1,
                "chunks_total": 2,
                "pages_done": 20,
                "pages_total": 40,
                "pages_per_min": 12.0,
                "eta_seconds": 100.0,
                "current_chunk": current_chunk,
                "last_chunk": perf,
            }
            (root / "jobs" / "LIVE1").mkdir(parents=True)
            (root / "jobs" / "LIVE1" / "status.json").write_text(
                _json.dumps(job_status), encoding="utf-8"
            )
            worker_status = {
                "pid": pid,
                "state": "running",
                "priority": "below_normal",
                "current_key": "LIVE1",
                "chunks_done": 1,
                "chunks_total": 2,
                "pages_done": 20,
                "pages_total": 40,
                "pages_per_min": 12.0,
                "eta_seconds": 100.0,
                "current_chunk": current_chunk,
                "last_chunk": perf,
                "started_at": now,
                "updated_at": now,
            }
            (root / "workers" / f"{pid}.json").write_text(
                _json.dumps(worker_status), encoding="utf-8"
            )
            gpu = {
                "name": "Test GPU",
                "memory_total_mb": 6144.0,
                "memory_used_mb": 3072.0,
                "memory_free_mb": 3072.0,
                "utilization_gpu_pct": 95.0,
                "utilization_memory_pct": 2.0,
                "temperature_c": 50.0,
                "power_w": 70.0,
            }
            with mock.patch.object(
                shadowshelf_remote, "_gpu_status", return_value=gpu
            ):
                status = shadowshelf_remote._status_obj(root)
            self.assertEqual(status["gpu"], gpu)
            self.assertEqual(status["counts"]["running"], 1)
            rw = status["workers"][0]
            self.assertEqual(rw["pages_done"], 20)
            self.assertEqual(rw["pages_total"], 40)
            self.assertEqual(rw["pages_per_min"], 12.0)
            self.assertEqual(rw["eta_seconds"], 100.0)
            self.assertIn("current_chunk_elapsed_seconds", rw)
            job = [j for j in status["jobs"] if j["attachment_key"] == "LIVE1"][0]
            self.assertEqual(job["state"], "running")
            self.assertEqual(job["last_chunk"]["pages"], 20)
            self.assertIn("current_chunk_elapsed_seconds", job)
            backlog = status["backlog"]
            self.assertEqual(backlog["pages_done"], 20)
            self.assertEqual(backlog["pages_total"], 40)
            self.assertEqual(backlog["pages_remaining"], 20)
            self.assertEqual(backlog["throughput_pages_per_min"], 12.0)
            self.assertAlmostEqual(backlog["eta_seconds"], 100.0)

    def test_push_restarts_workers_when_queued_jobs_remain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "custom.yml"
            cfg.write_text(
                "paths:\n"
                f"  root_dir: {root / 'mirror'}\n"
                f"  data_dir: {root / 'mirror' / 'data'}\n"
                f"  state_dir: {root / 'mirror' / 'state'}\n"
                "remote:\n"
                "  root: C:/tmp/shadowshelf\n",
                encoding="utf-8",
            )
            args = shadowshelf.build_parser().parse_args(
                ["push", "--config", str(cfg)]
            )

            class FakeCon:
                def execute(self, *a, **k):
                    return None

                def commit(self):
                    return None

                def close(self):
                    return None

            fake_snapshot = mock.Mock()
            status = {"jobs": [{"attachment_key": "PENDING1", "state": "queued"}]}
            with mock.patch.object(
                shadowshelf, "_snapshot_zotero_db", return_value=(None, fake_snapshot)
            ), mock.patch.object(
                shadowshelf, "_load_library", return_value=({}, [], [])
            ), mock.patch.object(
                shadowshelf, "_state_connect", return_value=FakeCon()
            ), mock.patch.object(
                shadowshelf, "_state_docs", return_value={}
            ), mock.patch.object(
                shadowshelf, "_remote_mkdirs"
            ), mock.patch.object(
                shadowshelf, "_upload_remote_scripts"
            ), mock.patch.object(
                shadowshelf, "_remote_json", return_value=status
            ), mock.patch.object(
                shadowshelf,
                "_start_remote_worker",
                return_value={"started": 2, "running": 2},
            ) as start:
                rc = shadowshelf.cmd_push(args)
            self.assertEqual(rc, 0)
            start.assert_called_once_with(args)

    def test_push_does_not_start_workers_when_nothing_is_queued(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "custom.yml"
            cfg.write_text(
                "paths:\n"
                f"  root_dir: {root / 'mirror'}\n"
                f"  data_dir: {root / 'mirror' / 'data'}\n"
                f"  state_dir: {root / 'mirror' / 'state'}\n"
                "remote:\n"
                "  root: C:/tmp/shadowshelf\n",
                encoding="utf-8",
            )
            args = shadowshelf.build_parser().parse_args(
                ["push", "--config", str(cfg)]
            )

            class FakeCon:
                def execute(self, *a, **k):
                    return None

                def commit(self):
                    return None

                def close(self):
                    return None

            fake_snapshot = mock.Mock()
            with mock.patch.object(
                shadowshelf, "_snapshot_zotero_db", return_value=(None, fake_snapshot)
            ), mock.patch.object(
                shadowshelf, "_load_library", return_value=({}, [], [])
            ), mock.patch.object(
                shadowshelf, "_state_connect", return_value=FakeCon()
            ), mock.patch.object(
                shadowshelf, "_state_docs", return_value={}
            ), mock.patch.object(
                shadowshelf, "_remote_mkdirs"
            ), mock.patch.object(
                shadowshelf, "_upload_remote_scripts"
            ), mock.patch.object(
                shadowshelf,
                "_remote_json",
                return_value={"jobs": [{"attachment_key": "DONE1", "state": "done"}]},
            ), mock.patch.object(
                shadowshelf, "_start_remote_worker"
            ) as start:
                rc = shadowshelf.cmd_push(args)
            self.assertEqual(rc, 0)
            start.assert_not_called()

    def test_process_job_collects_assets_and_cleans_incoming(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            (root / "incoming" / "JOB1.pdf").write_bytes(b"%PDF")
            manifest = {
                "attachment_key": "JOB1",
                "citekey": "paper20",
                "asset_name": "paper20",
                "page_count": 1,
                "source_size": 4,
                "source_mtime_ns": 10,
                "engine_version": "eng",
                "pipeline": {"chunk_pages": 20, "image_assets": True, "image_ocr": True},
            }
            (root / "incoming" / "JOB1.json").write_text(
                __import__("json").dumps(manifest), encoding="utf-8"
            )

            def fake_convert(converter, req):
                out = Path(req["out"])
                adir = Path(req["asset_dir"])
                adir.mkdir(parents=True, exist_ok=True)
                (adir / "fig-p0001-001.png").write_bytes(b"png")
                (adir / "fig-p0001-001.txt").write_text("figure text\n")
                out.write_text(
                    f"![Figure p. 1]({req['asset_rel_prefix']}/fig-p0001-001.png)\n",
                    encoding="utf-8",
                )
                out.with_suffix(".assets.json").write_text(
                    '{"files":["fig-p0001-001.png","fig-p0001-001.txt"],"figures":1}\n',
                    encoding="utf-8",
                )
                return {
                    "ok": True,
                    "elapsed": 0.1,
                    "perf": {
                        "elapsed": 0.1,
                        "pages": 1,
                        "pages_per_min": 600.0,
                        "convert_seconds": 0.08,
                        "postprocess_seconds": 0.02,
                        "stages": {
                            "doc_build": {
                                "scope": "document",
                                "count": 1,
                                "total_s": 0.08,
                                "avg_s": 0.08,
                                "max_s": 0.08,
                            }
                        },
                        "formula": {
                            "formula_elements": 0,
                            "code_elements": 0,
                            "vlm_batches": 0,
                            "vlm_tokens": 0,
                            "vlm_seconds": 0.0,
                            "vlm_errors": 0,
                            "vlm_stop_reasons": {},
                        },
                        "gpu": None,
                        "memory": None,
                    },
                }

            with mock.patch.object(
                shadowshelf_remote, "_load_cached_converter", return_value=object()
            ), mock.patch.object(
                shadowshelf_remote.dw, "convert_chunk", side_effect=fake_convert
            ):
                shadowshelf_remote._process_job(
                    root, "JOB1", manifest, {}, priority="below_normal"
                )
            self.assertFalse((root / "incoming" / "JOB1.pdf").exists())
            self.assertFalse((root / "incoming" / "JOB1.json").exists())
            self.assertFalse((root / "jobs" / "JOB1").exists())
            out_md = (root / "out" / "JOB1.md").read_text(encoding="utf-8")
            self.assertIn("assets/paper20/fig-p0001-001.png", out_md)
            out_obj = __import__("json").loads(
                (root / "out" / "JOB1.json").read_text(encoding="utf-8")
            )
            self.assertEqual(out_obj["state"], "done")
            self.assertEqual(out_obj["assets_count"], 2)
            self.assertEqual(out_obj["pages_done"], 1)
            self.assertEqual(out_obj["pages_total"], 1)
            self.assertEqual(out_obj["perf"]["measured_pages"], 1)
            self.assertIn("last_chunk", out_obj["perf"])
            with zipfile.ZipFile(root / "out" / "JOB1.assets.zip") as zf:
                self.assertEqual(
                    sorted(zf.namelist()),
                    ["fig-p0001-001.png", "fig-p0001-001.txt"],
                )
            st = shadowshelf_remote._status_obj(root)
            self.assertEqual(st["counts"]["done"], 1)
            self.assertTrue((root / "logs" / "performance.jsonl").exists())
            perf_status = shadowshelf_remote._status_obj(
                root, include_performance=True
            )
            self.assertEqual(perf_status["performance"]["total_records"], 1)
            history = shadowshelf_remote._read_history_records(root)
            self.assertEqual(
                [r["event"] for r in history], ["job_start", "job_done"]
            )
            self.assertEqual(history[0]["job"], "JOB1")
            self.assertEqual(history[0]["page_count"], 1)
            self.assertEqual(history[0]["pipeline"]["chunk_pages"], 20)
            self.assertEqual(
                history[1]["duration_seconds"], round(out_obj["duration"], 3)
            )
            self.assertEqual(history[1]["chars"], out_obj["chars"])
            # ack/drop cleanup must never remove durable logs.
            shadowshelf_remote._remove_key_files(root, "JOB1", all_files=True)
            self.assertTrue((root / "logs" / "history.jsonl").exists())
            self.assertTrue((root / "logs" / "performance.jsonl").exists())

    def test_process_job_records_failure_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            (root / "incoming" / "JOBERR.pdf").write_bytes(b"%PDF")
            manifest = {
                "attachment_key": "JOBERR",
                "citekey": "broken20",
                "asset_name": "broken20",
                "source_name": "broken.pdf",
                "page_count": 40,
                "source_size": 4,
                "source_mtime_ns": 10,
                "engine_version": "eng",
                "pipeline": {"chunk_pages": 20, "ocr": True, "formula": True},
            }
            (root / "incoming" / "JOBERR.json").write_text(
                __import__("json").dumps(manifest), encoding="utf-8"
            )
            with mock.patch.object(
                shadowshelf_remote,
                "_load_cached_converter",
                side_effect=RuntimeError("model boom"),
            ):
                shadowshelf_remote._process_job(
                    root, "JOBERR", manifest, {}, priority="below_normal"
                )
            records = shadowshelf_remote._read_history_records(root)
            errors = [r for r in records if r.get("event") == "job_error"]
            self.assertEqual(len(errors), 1)
            rec = errors[0]
            self.assertEqual(rec["job"], "JOBERR")
            self.assertEqual(rec["citekey"], "broken20")
            self.assertEqual(rec["error_type"], "RuntimeError")
            self.assertIn("model boom", rec["error"])
            self.assertEqual(rec["chunks_total"], 2)
            self.assertEqual(rec["pipeline"]["chunk_pages"], 20)
            self.assertFalse((root / "incoming" / "JOBERR.pdf").exists())

    def test_durable_local_history_and_remote_log_archive(self):
        import json as _json

        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            shadowshelf._append_local_history(
                state_dir, "update_start", engine_version="e1"
            )
            shadowshelf._append_local_history(
                state_dir,
                "document_error",
                attachment_key="ATT1",
                error="boom",
            )
            local_records = [
                _json.loads(line)
                for line in (state_dir / "history.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                [r["event"] for r in local_records],
                ["update_start", "document_error"],
            )
            self.assertEqual(local_records[1]["attachment_key"], "ATT1")

            args = argparse.Namespace(
                remote_host="filmcutter", remote_root="C:/tmp/shadowshelf"
            )

            archive = state_dir / "remote-logs"
            archive.mkdir(parents=True)
            (archive / "history.jsonl").write_text(
                '{"event":"old_local"}\n', encoding="utf-8"
            )

            def fake_scp(_args, sources, target, timeout=0):
                name = sources[0].rsplit("/", 1)[-1]
                if name == "history.jsonl":
                    payload = (
                        '{"event":"old_local"}\n'
                        '{"event":"remote_new"}\n'
                    )
                elif name == "performance.jsonl":
                    payload = '{"job":"R1"}\n'
                else:
                    payload = f"content:{name}"
                Path(target).write_text(payload, encoding="utf-8")

            with mock.patch.object(
                shadowshelf, "_run_scp", side_effect=fake_scp
            ):
                synced = shadowshelf._archive_remote_logs(args, state_dir)
            self.assertEqual(
                synced, ["worker.log", "performance.jsonl", "history.jsonl"]
            )
            self.assertEqual(
                (archive / "history.jsonl").read_text(encoding="utf-8"),
                '{"event":"old_local"}\n{"event":"remote_new"}\n',
            )
            self.assertEqual(
                (archive / "performance.jsonl").read_text(encoding="utf-8"),
                '{"job":"R1"}\n',
            )
            # If a remote log disappears later, the local permanent archive
            # must remain intact.
            def missing_history(_args, sources, target, timeout=0):
                name = sources[0].rsplit("/", 1)[-1]
                if name == "history.jsonl":
                    raise RuntimeError("remote log gone")
                Path(target).write_text(f"content:{name}", encoding="utf-8")

            with mock.patch.object(
                shadowshelf, "_run_scp", side_effect=missing_history
            ):
                synced2 = shadowshelf._archive_remote_logs(args, state_dir)
            self.assertEqual(synced2, ["worker.log", "performance.jsonl"])
            self.assertEqual(
                (archive / "history.jsonl").read_text(encoding="utf-8"),
                '{"event":"old_local"}\n{"event":"remote_new"}\n',
            )
            # Duplicate log lines inside one file are preserved; only the
            # already-cached prefix is not appended twice.
            target = archive / "dupes.log"
            incoming = archive / "dupes.tmp"
            target.write_text("same\nsame\nold\n", encoding="utf-8")
            incoming.write_text("same\nsame\nold\nsame\nnew\n", encoding="utf-8")
            shadowshelf._merge_log_into_archive(target, incoming)
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                "same\nsame\nold\nsame\nnew\n",
            )
            # History fields must not collide with the positional root arg.
            remote_root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(remote_root)
            shadowshelf_remote._append_history(
                remote_root,
                "worker_start",
                pid=1,
                priority="normal",
                remote_root=str(remote_root),
                hostname="host",
            )
            remote_history = shadowshelf_remote._read_history_records(remote_root)
            self.assertEqual(remote_history[0]["remote_root"], str(remote_root))

    def test_status_cli_json_simple_remote_and_human_modes(self):
        import contextlib
        import io
        import json as _json
        import os as _os

        last_chunk = {
            "elapsed": 300.0,
            "pages": 20,
            "pages_per_min": 4.0,
            "stages": {
                "doc_enrich": {
                    "scope": "document",
                    "count": 1,
                    "total_s": 250.0,
                }
            },
            "formula": {
                "formula_elements": 2,
                "vlm_tokens": 1000,
                "vlm_seconds": 200.0,
            },
            "gpu": {
                "total_mb": 6144.0,
                "reserved_mb": 3072.0,
                "peak_reserved_mb": 3584.0,
            },
        }
        chunk = {
            "index": 13,
            "number": 14,
            "total": 53,
            "first": 261,
            "last": 280,
            "pages": 20,
            "started_at": "2026-12-19T01:59:00+00:00",
        }
        data = {
            "schema": "shadowshelf-status-v1",
            "generated_at": "2026-12-19T02:00:00+00:00",
            "ready": False,
            "state": "running",
            "local": {
                "initialized": True,
                "config_path": None,
                "state_dir": "/tmp/state",
                "output_dir": "/tmp/out",
                "engine_version": "eng",
                "last_finished": "2026-12-19T01:00:00+00:00",
                "last_pull_finished": None,
                "last_summary": {"jobs": 1},
                "last_push": None,
                "last_pull": None,
                "documents": {
                    "by_status": {"ok": 4},
                    "ok": 4,
                    "indexed_pages": 36,
                },
                "in_progress": [],
                "errors": [],
                "chunk_cache": {"documents": 0, "bytes": 0},
                "markdown_files": 4,
                "library_bib_bytes": 1000,
                "index_tsv_bytes": 500,
            },
            "remote": {
                "reachable": True,
                "config": {"host": "filmcutter", "root": "C:/tmp"},
                "generated_at": "2026-12-19T02:00:00+00:00",
                "gpu": {
                    "name": "GTX 1660 Ti",
                    "memory_used_mb": 4096,
                    "memory_total_mb": 6144,
                    "utilization_gpu_pct": 88,
                    "utilization_memory_pct": 5,
                    "temperature_c": 50,
                    "power_w": 80,
                },
                "workers": [
                    {
                        "pid": 123,
                        "state": "running",
                        "priority": "below_normal",
                        "current_key": "ZZGNRZJA",
                        "chunks_done": 13,
                        "chunks_total": 53,
                        "pages_done": 260,
                        "pages_total": 1060,
                        "pages_per_min": 3.2,
                        "eta_seconds": 3600,
                        "current_chunk": chunk,
                        "current_chunk_elapsed_seconds": 83,
                    }
                ],
                "counts": {"queued": 818, "running": 1, "done": 1, "error": 0},
                "chunks": {"done": 34, "total": 7889},
                "backlog": {
                    "pages_done": 660,
                    "pages_total": 149773,
                    "pages_remaining": 149113,
                    "throughput_pages_per_min": 3.2,
                    "eta_seconds": 2795400,
                },
                "jobs": [
                    {
                        "attachment_key": "ZZGNRZJA",
                        "state": "running",
                        "chunks_done": 13,
                        "chunks_total": 53,
                        "pages_done": 260,
                        "pages_total": 1060,
                        "pages_per_min": 3.2,
                        "eta_seconds": 3600,
                        "current_chunk": chunk,
                        "current_chunk_elapsed_seconds": 83,
                        "last_chunk": last_chunk,
                    },
                    {
                        "attachment_key": "P6BWJSBZ",
                        "state": "queued",
                        "chunks_total": 33,
                        "pages_total": 650,
                    },
                ],
                "performance": {
                    "total_records": 1,
                    "records": [
                        {
                            "finished_at": "2026-12-19T01:42:02+00:00",
                            "job": "LIVE1",
                            "chunk": 1,
                            "chunk_total": 2,
                            "pages": 20,
                            "seconds": 300.0,
                            "pages_per_min": 4.0,
                            "stages": {"doc_enrich": 250.0, "ocr": 12.0},
                            "formula": {
                                "elements": 2,
                                "vlm_tokens": 1000,
                                "tokens_per_s": 5.0,
                            },
                            "gpu": {
                                "peak_reserved_mb": 3584.0,
                                "total_mb": 6144.0,
                            },
                        }
                    ],
                },
            },
        }

        def run(args):
            buf = io.StringIO()
            with mock.patch.object(
                shadowshelf, "_collect_status_data", return_value=data
            ), contextlib.redirect_stdout(buf):
                rc = shadowshelf.cmd_status(args)
            self.assertEqual(rc, 0)
            return buf.getvalue()

        full = _json.loads(
            run(argparse.Namespace(json=True, simple=False, remote=False, performance=True))
        )
        self.assertEqual(full["schema"], "shadowshelf-status-v1")
        self.assertEqual(full["state"], "running")
        self.assertIn("local", full)
        self.assertEqual(full["remote"]["performance"]["total_records"], 1)

        simple_json = _json.loads(
            run(argparse.Namespace(json=True, simple=True, remote=False, performance=False))
        )
        self.assertEqual(simple_json["state"], "running")
        self.assertEqual(simple_json["pages_done"], 660)
        self.assertEqual(simple_json["eta_seconds"], 2795400)
        self.assertNotIn("local", simple_json)
        self.assertNotIn("remote", simple_json)

        simple_text = run(
            argparse.Namespace(json=False, simple=True, remote=False, performance=False)
        )
        self.assertIn("ready: false\n", simple_text)
        self.assertIn("state: running\n", simple_text)
        self.assertIn("pages_done: 660\n", simple_text)
        self.assertIn("eta_seconds: 2795400 (", simple_text)
        self.assertNotIn("\x1b[", simple_text)

        remote_json = _json.loads(
            run(argparse.Namespace(json=True, simple=False, remote=True, performance=True))
        )
        self.assertNotIn("local", remote_json)
        self.assertIn("remote", remote_json)
        self.assertEqual(remote_json["remote"]["performance"]["total_records"], 1)

        with mock.patch.dict(_os.environ, {"SHADOWSHELF_COLOR": "always"}, clear=False):
            human_color = run(
                argparse.Namespace(json=False, simple=False, remote=True, performance=True)
            )
        self.assertIn("\x1b[", human_color)
        self.assertIn("GTX 1660 Ti", human_color)
        self.assertIn("Performance history", human_color)
        self.assertIn("ZZGNRZJA", human_color)
        self.assertIn("█", human_color)
        with mock.patch.dict(_os.environ, {"SHADOWSHELF_COLOR": "never"}, clear=False):
            human_plain = run(
                argparse.Namespace(json=False, simple=False, remote=True, performance=True)
            )
        self.assertNotIn("\x1b[", human_plain)
        self.assertIn("Performance history", human_plain)

    def test_performance_history_append_and_status_include(self):
        import json as _json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            (root / "incoming" / "P1.json").write_text(
                _json.dumps(
                    {
                        "attachment_key": "P1",
                        "page_count": 40,
                        "pipeline": {"chunk_pages": 20},
                    }
                ),
                encoding="utf-8",
            )
            (root / "jobs" / "P1").mkdir(parents=True)
            history_item = {
                "index": 0,
                "number": 1,
                "total": 2,
                "first": 1,
                "last": 20,
                "pages": 20,
                "seconds": 120.0,
                "pages_per_min": 10.0,
                "finished_at": "2026-12-19T01:00:00+00:00",
                "stages": {"doc_enrich": {"total_s": 100.0}, "ocr": 5.0},
                "formula": {
                    "formula_elements": 3,
                    "vlm_tokens": 900,
                    "vlm_seconds": 90.0,
                    "vlm_errors": 0,
                    "vlm_stop_reasons": {"unspecified": 3},
                },
                "gpu": {
                    "total_mb": 6144.0,
                    "reserved_mb": 3072.0,
                    "peak_reserved_mb": 3456.0,
                },
                "memory": None,
            }
            (root / "jobs" / "P1" / "status.json").write_text(
                _json.dumps(
                    {
                        "attachment_key": "P1",
                        "state": "running",
                        "worker_pid": 99999999,
                        "chunks_done": 1,
                        "chunks_total": 2,
                        "chunk_history": [history_item],
                    }
                ),
                encoding="utf-8",
            )
            direct_record = shadowshelf_remote._make_performance_record(
                "P0", history_item, eta_seconds=60.0
            )
            shadowshelf_remote._append_performance_record(root, direct_record)
            self.assertTrue((root / "logs" / "performance.jsonl").exists())
            file_records = shadowshelf_remote._read_performance_records(root)
            self.assertEqual(len(file_records), 1)
            self.assertEqual(file_records[0]["formula"]["elements"], 3)
            self.assertEqual(file_records[0]["formula"]["tokens_per_s"], 10.0)
            self.assertEqual(file_records[0]["stages"]["doc_enrich"], 100.0)
            status = shadowshelf_remote._status_obj(root, include_performance=True)
            perf = status["performance"]
            self.assertEqual(perf["total_records"], 2)
            self.assertEqual(
                sorted(r["job"] for r in perf["records"]), ["P0", "P1"]
            )
            self.assertEqual(perf["records"][1]["formula"]["vlm_tokens"], 900)
            self.assertNotIn(
                "performance", shadowshelf_remote._status_obj(root)
            )

    def test_reusable_output_path_supports_metadata_rename_without_reconvert(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "data"
            output_dir.mkdir()
            old_path = output_dir / "old_citekey" / "doc.md"
            old_path.parent.mkdir()
            old_path.write_text("---\ntitle: old\n---\n\nbody\n", encoding="utf-8")
            new_path = output_dir / "new_citekey" / "doc.md"
            old = {"output_rel": "old_citekey/doc.md"}
            self.assertEqual(
                shadowshelf._reusable_output_path(output_dir, old, new_path),
                old_path,
            )
            self.assertIsNone(
                shadowshelf._reusable_output_path(
                    output_dir, {"output_rel": "missing.md"}, new_path
                )
            )
            new_path.parent.mkdir()
            new_path.write_text("---\ntitle: new\n---\n\nbody\n", encoding="utf-8")
            self.assertEqual(
                shadowshelf._reusable_output_path(output_dir, old, new_path),
                old_path,
            )
            self.assertEqual(
                shadowshelf._reusable_output_path(
                    output_dir, {"output_rel": "missing.md"}, new_path
                ),
                new_path,
            )

    def test_apply_worker_priority_accepts_known_values(self):
        got = shadowshelf_remote._apply_worker_priority("below_normal")
        self.assertIn(got, ("below_normal", "normal"))
        got2 = shadowshelf_remote._apply_worker_priority("bogus")
        self.assertIn(got2, ("below_normal", "normal"))

    def test_remote_join_normalizes_slashes(self):
        self.assertEqual(
            shadowshelf._remote_join("C:/Users/x/shadowshelf/", "incoming", "A.pdf"),
            "C:/Users/x/shadowshelf/incoming/A.pdf",
        )

    def test_default_config_location_is_user_config_dir(self):
        import os as _os
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xdg = root / "xdg"
            with mock.patch.dict(_os.environ, {"XDG_CONFIG_HOME": str(xdg)}):
                self.assertEqual(
                    shadowshelf._default_config_path(),
                    xdg / "shadowshelf" / "config.yml",
                )
            cfg = root / "home" / ".config" / "shadowshelf" / "config.yml"
            cfg.parent.mkdir(parents=True)
            cfg.write_text("paths:\n  output_subdir: testdocs\n", encoding="utf-8")
            with mock.patch.object(shadowshelf, "DEFAULT_CONFIG_PATH", cfg), \
                    mock.patch.dict(_os.environ, {"SHADOWSHELF_CONFIG": ""}):
                chosen, loaded = shadowshelf._load_config(None)
            self.assertEqual(chosen, cfg)
            self.assertEqual(loaded["paths"]["output_subdir"], "testdocs")

    def test_remote_ssh_and_scp_do_not_override_port(self):
        args = argparse.Namespace(
            remote_connect_timeout=20, remote_host="filmcutter"
        )
        ssh_cmd = shadowshelf._ssh_base(args)
        scp_cmd = shadowshelf._scp_base(args)
        self.assertNotIn("-p", ssh_cmd)
        self.assertNotIn("-P", scp_cmd)
        self.assertEqual(ssh_cmd[-1], "filmcutter")


if __name__ == "__main__":
    unittest.main()
