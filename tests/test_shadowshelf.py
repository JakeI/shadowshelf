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
                return {"ok": True, "elapsed": 0.1}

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
            with zipfile.ZipFile(root / "out" / "JOB1.assets.zip") as zf:
                self.assertEqual(
                    sorted(zf.namelist()),
                    ["fig-p0001-001.png", "fig-p0001-001.txt"],
                )
            st = shadowshelf_remote._status_obj(root)
            self.assertEqual(st["counts"]["done"], 1)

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
