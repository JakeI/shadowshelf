import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import shadowshelf  # noqa: E402
import shadowshelf_remote  # noqa: E402


def write_config(tmp: Path, *, zotero_priority=10, single_priority=100, interval=2.5):
    cfg = tmp / "config.yml"
    cfg.write_text(
        "paths:\n"
        f"  root_dir: {tmp / 'mirror'}\n"
        f"  data_dir: {tmp / 'mirror' / 'data'}\n"
        f"  state_dir: {tmp / 'mirror' / 'state'}\n"
        "remote:\n"
        "  root: C:/tmp/shadowshelf\n"
        "  priorities:\n"
        f"    zotero: {zotero_priority}\n"
        f"    single: {single_priority}\n"
        "watch:\n"
        f"  interval: {interval}\n",
        encoding="utf-8",
    )
    return cfg


def capture_stdout(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn()
    return rc, buf.getvalue()


def fake_perf(pages=1):
    return {
        "elapsed": 0.01,
        "pages": pages,
        "pages_per_min": 600.0,
        "convert_seconds": 0.01,
        "postprocess_seconds": 0.0,
        "stages": {
            "doc_build": {
                "scope": "document",
                "count": 1,
                "total_s": 0.01,
                "avg_s": 0.01,
                "max_s": 0.01,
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
    }


def make_manifest(key, *, priority=10, kind="zotero", page_count=1, **extra):
    m = {
        "attachment_key": key,
        "citekey": key.lower(),
        "asset_name": key.lower(),
        "source_name": f"{key}.pdf",
        "page_count": page_count,
        "source_size": 4,
        "source_mtime_ns": 10,
        "engine_version": "eng",
        "kind": kind,
        "priority": priority,
        "pipeline": {
            "chunk_pages": 20,
            "image_assets": True,
            "image_ocr": True,
            "ocr": True,
            "formula": True,
        },
    }
    m.update(extra)
    return m


class RemotePriorityTests(unittest.TestCase):
    def test_pending_manifests_order_priority_then_fifo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            incoming = root / "incoming"
            for key, prio, mtime in [
                ("ZOT1", 10, 100.0),
                ("SINGLE_A", 100, 300.0),
                ("SINGLE_B", 100, 200.0),
                ("MID", 50, 400.0),
            ]:
                p = incoming / f"{key}.json"
                p.write_text(json.dumps(make_manifest(key, priority=prio)), encoding="utf-8")
                os.utime(p, (mtime, mtime))
            order = [m["attachment_key"] for _, m in shadowshelf_remote._pending_manifests(root)]
            self.assertEqual(order, ["SINGLE_B", "SINGLE_A", "MID", "ZOT1"])

    def test_preempts_at_chunk_boundary_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            incoming = root / "incoming"
            (incoming / "JOBZ.pdf").write_bytes(b"%PDF")
            zman = make_manifest("JOBZ", priority=10, page_count=40)
            (incoming / "JOBZ.json").write_text(json.dumps(zman), encoding="utf-8")
            calls = []

            def fake_convert(converter, req):
                calls.append((req["first"], req["last"]))
                if req["first"] == 1:
                    # A single-file job arrives while the Zotero chunk is running.
                    (incoming / "SINGLE1.pdf").write_bytes(b"%PDF")
                    (incoming / "SINGLE1.json").write_text(
                        json.dumps(
                            make_manifest(
                                "SINGLE1",
                                priority=100,
                                kind="single",
                                single=True,
                                source_path="/tmp/SINGLE1.pdf",
                                output_dir=None,
                                cwd="/tmp",
                            )
                        ),
                        encoding="utf-8",
                    )
                out = Path(req["out"])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(f"pages {req['first']}-{req['last']}\n", encoding="utf-8")
                out.with_suffix(".assets.json").write_text(
                    '{"files":[],"figures":0}\n', encoding="utf-8"
                )
                return {"ok": True, "elapsed": 0.01, "perf": fake_perf(req["last"] - req["first"] + 1)}

            with mock.patch.object(
                shadowshelf_remote, "_load_cached_converter", return_value=object()
            ), mock.patch.object(
                shadowshelf_remote.dw, "convert_chunk", side_effect=fake_convert
            ):
                result = shadowshelf_remote._process_job(
                    root, "JOBZ", zman, {}, priority="below_normal"
                )
                self.assertEqual(result, "paused")
                self.assertTrue((incoming / "JOBZ.json").exists())
                self.assertTrue((incoming / "SINGLE1.json").exists())
                st = json.loads(
                    (root / "jobs" / "JOBZ" / "status.json").read_text(encoding="utf-8")
                )
                self.assertEqual(st["state"], "queued")
                self.assertTrue(st["paused"])
                self.assertEqual(st["chunks_done"], 1)
                self.assertEqual(st["chunks_total"], 2)
                self.assertFalse((root / "out" / "JOBZ.md").exists())

                pending = shadowshelf_remote._pending_manifests(root)
                self.assertEqual(
                    [m["attachment_key"] for _, m in pending],
                    ["SINGLE1", "JOBZ"],
                )
                single_manifest = pending[0][1]
                self.assertEqual(
                    shadowshelf_remote._process_job(
                        root, "SINGLE1", single_manifest, {}, priority="below_normal"
                    ),
                    "done",
                )
                self.assertEqual(
                    shadowshelf_remote._process_job(
                        root, "JOBZ", pending[1][1], {}, priority="below_normal"
                    ),
                    "done",
                )
            self.assertEqual(calls, [(1, 20), (1, 1), (21, 40)])
            self.assertTrue((root / "out" / "SINGLE1.md").exists())
            self.assertTrue((root / "out" / "JOBZ.md").exists())
            out_obj = json.loads((root / "out" / "SINGLE1.json").read_text(encoding="utf-8"))
            self.assertEqual(out_obj["kind"], "single")
            self.assertEqual(out_obj["priority"], 100)
            history = shadowshelf_remote._read_history_records(root)
            self.assertIn("job_paused", [r["event"] for r in history])


class RemoteEncodingTests(unittest.TestCase):
    def test_status_json_is_ascii_safe_for_legacy_windows_charmap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            manifest = make_manifest("UNI1")
            manifest["source_name"] = "ţesţ.pdf"
            manifest["source_path"] = "C:/docs/ţesţ.pdf"
            (root / "incoming" / "UNI1.json").write_text(
                json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
            )
            args = shadowshelf_remote.build_parser().parse_args(
                ["status", "--root", str(root)]
            )
            rc, out = capture_stdout(lambda: shadowshelf_remote.cmd_status(args))
            self.assertEqual(rc, 0)
            # Must survive cp1252 / ascii-only stdio without raising.
            out.encode("ascii")
            payload = json.loads(out)
            job = payload["jobs"][0]
            self.assertEqual(job["source_name"], "ţesţ.pdf")

    def test_remote_cli_command_forces_utf8_python_mode(self):
        args = unittest.mock.Mock(
            remote_root="C:/remote",
            remote_script="shadowshelf_remote.py",
            remote_python="C:/remote/.venv/Scripts/python.exe",
        )
        cmd = shadowshelf._remote_cli_command(args, "status")
        self.assertIn("-X utf8", cmd)
        self.assertLess(cmd.index("-X utf8"), cmd.index("shadowshelf_remote.py"))


class SingleHelpersTests(unittest.TestCase):
    def test_expand_inputs_defaults_and_dedupe(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            a = d / "a.pdf"
            b = d / "b.PDF"
            sub = d / "sub"
            sub.mkdir()
            c = sub / "c.pdf"
            for f in (a, b, c):
                f.write_bytes(b"%PDF")
            (d / "note.txt").write_text("x")
            files, missing = shadowshelf._expand_single_inputs([], d)
            self.assertEqual([p.name for p in files], ["a.pdf", "b.PDF"])
            self.assertEqual(missing, [])
            files, missing = shadowshelf._expand_single_inputs(["sub", "*.pdf", str(a)], d)
            self.assertEqual({p.name for p in files}, {"a.pdf", "b.PDF", "c.pdf"})
            self.assertEqual(missing, [])
            files, missing = shadowshelf._expand_single_inputs(["nope.pdf"], d)
            self.assertEqual(files, [])
            self.assertEqual(missing, ["nope.pdf"])

    def test_key_and_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "paper.pdf"
            key = shadowshelf._single_key(src)
            self.assertTrue(key.startswith("single-"))
            self.assertEqual(key, shadowshelf._single_key(src))
            rec = shadowshelf._single_record_for_source(
                src.resolve(), output_dir=None, cwd=Path(tmp), asset_name="paper"
            )
            dest = shadowshelf._single_destination(rec)
            self.assertEqual(dest["markdown"], str(src.parent.resolve() / "paper.md"))
            self.assertEqual(
                dest["assets"], str(src.parent.resolve() / "assets" / "paper")
            )
            outdir = Path(tmp) / "out"
            rec2 = shadowshelf._single_record_for_source(
                src.resolve(), output_dir=outdir, cwd=Path(tmp), asset_name="paper"
            )
            dest2 = shadowshelf._single_destination(rec2)
            self.assertEqual(dest2["markdown"], str(outdir / "paper.md"))
            self.assertEqual(dest2["assets"], str(outdir / "assets" / "paper"))


class WatchHistoryTests(unittest.TestCase):
    def test_history_newest_first_limit_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = write_config(tmp)
            state = tmp / "mirror" / "state"
            shadowshelf._record_action_history(state, "push", {"sent": 1})
            shadowshelf._record_action_history(state, "pull", {"pulled": 2}, status="error")
            shadowshelf._record_action_history(state, "single push", {"sent": 3})
            records = shadowshelf._read_action_history(state)
            self.assertEqual([r["action"] for r in records], ["single push", "pull", "push"])
            self.assertEqual(len(shadowshelf._read_action_history(state, limit=2)), 2)
            args = shadowshelf.build_parser().parse_args(
                ["push", "--history=2", "--json", "--config", str(cfg)]
            )
            rc, out = capture_stdout(lambda: shadowshelf.cmd_push(args))
            self.assertEqual(rc, 0)
            payload = json.loads(out)
            self.assertEqual(len(payload), 2)
            self.assertEqual(payload[0]["action"], "single push")

    def test_watch_loop_repeats_until_interrupt(self):
        ticks = []

        def render(first):
            ticks.append(first)
            if len(ticks) >= 3:
                raise KeyboardInterrupt

        args = shadowshelf.build_parser().parse_args(
            ["status", "--watch", "--json", "--watch-interval", "0.5", "--config", "/nope"]
        )
        with mock.patch.object(shadowshelf.time, "sleep") as sleep:
            rc = shadowshelf._watch_loop(args, render)
        self.assertEqual(rc, 0)
        self.assertEqual(ticks, [True, False, False])
        self.assertEqual(sleep.call_count, 2)

    def test_config_priorities_and_push_watch_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = write_config(tmp, zotero_priority=30, single_priority=70, interval=1.25)
            args = shadowshelf.build_parser().parse_args(
                [
                    "push",
                    "--watch",
                    "--config",
                    str(cfg),
                    "--zotero-dir",
                    str(tmp / "zotero"),
                    "--quiet",
                ]
            )
            shadowshelf._resolve_runtime(args)
            self.assertEqual(args.remote_zotero_priority, 30)
            self.assertEqual(args.remote_single_priority, 70)
            self.assertEqual(args.watch_interval, 1.25)

            class FakeCon:
                def execute(self, *a, **k):
                    return None

                def commit(self):
                    return None

                def close(self):
                    return None

            snapshot = mock.Mock()
            with mock.patch.object(
                shadowshelf, "_snapshot_zotero_db", return_value=(None, snapshot)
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
                shadowshelf, "_remote_json", return_value={"jobs": []}
            ), mock.patch.object(
                shadowshelf, "_start_remote_worker"
            ), mock.patch.object(
                shadowshelf, "_run_watch_status", return_value=0
            ) as watch:
                rc = shadowshelf.cmd_push(args)
            self.assertEqual(rc, 0)
            watch.assert_called_once()
            history = shadowshelf._read_action_history(tmp / "mirror" / "state")
            self.assertEqual(history[0]["action"], "push")
            self.assertEqual(history[0]["summary"]["sent"], 0)


class SingleCommandTests(unittest.TestCase):
    def _push_args(self, tmp: Path, cfg: Path, pdf: Path, *extra):
        return shadowshelf.build_parser().parse_args(
            [
                "single",
                "push",
                str(pdf),
                "--config",
                str(cfg),
                "--json",
                *extra,
            ]
        )

    def test_single_push_and_transition_to_watch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = write_config(tmp, single_priority=120)
            pdf = tmp / "inputs" / "paper.pdf"
            pdf.parent.mkdir(parents=True)
            pdf.write_bytes(b"%PDF")
            outdir = tmp / "out"
            args = self._push_args(tmp, cfg, pdf, "--output", str(outdir), "--watch")
            uploaded = {}

            def fake_scp(args_, sources, target, **kwargs):
                src = Path(sources[0])
                if src.suffix == ".json":
                    uploaded["manifest"] = json.loads(src.read_text(encoding="utf-8"))
                    uploaded["target"] = target

            with mock.patch.object(
                shadowshelf, "_remote_mkdirs"
            ), mock.patch.object(
                shadowshelf, "_upload_remote_scripts"
            ), mock.patch.object(
                shadowshelf,
                "_remote_json",
                side_effect=lambda a, cmd, *x, **k: {"jobs": []} if cmd == "status" else {},
            ), mock.patch.object(
                shadowshelf, "_run_scp", side_effect=fake_scp
            ), mock.patch.object(
                shadowshelf, "_pdf_page_count", return_value=3
            ), mock.patch.object(
                shadowshelf, "_start_remote_worker"
            ) as start, mock.patch.object(
                shadowshelf, "_run_watch_single_status", return_value=0
            ) as watch:
                rc, out = capture_stdout(lambda: shadowshelf.cmd_single_push(args))
            self.assertEqual(rc, 0)
            payload = json.loads(out)
            self.assertEqual(payload["schema"], "shadowshelf-single-push-v1")
            self.assertEqual(payload["summary"]["sent"], 1)
            self.assertEqual(payload["output_dir"], str(outdir.resolve()))
            m = uploaded["manifest"]
            self.assertEqual(m["kind"], "single")
            self.assertTrue(m["single"])
            self.assertEqual(m["priority"], 120)
            self.assertEqual(m["source_path"], str(pdf.resolve()))
            self.assertEqual(m["output_dir"], str(outdir.resolve()))
            self.assertEqual(m["cwd"], str(Path.cwd()))
            self.assertEqual(m["page_count"], 3)
            start.assert_called_once()
            watch.assert_called_once()
            records = shadowshelf._load_single_records(tmp / "mirror" / "state")
            self.assertEqual(len(records), 1)
            rec = next(iter(records.values()))
            self.assertEqual(rec["destination_md"], str(outdir.resolve() / "paper.md"))
            self.assertEqual(
                rec["destination_assets"],
                str(outdir.resolve() / "assets" / "paper"),
            )
            hist = shadowshelf._read_action_history(tmp / "mirror" / "state")
            self.assertEqual(hist[0]["action"], "single push")
            self.assertEqual(hist[0]["summary"]["sent"], 1)

    def _setup_single_pull(self, tmp: Path, *, output_dir=None, engine="eng", priority=100):
        cfg = write_config(tmp)
        src_dir = tmp / "src"
        src_dir.mkdir(exist_ok=True)
        pdf = src_dir / "paper.pdf"
        pdf.write_bytes(b"%PDF")
        state = tmp / "mirror" / "state"
        key = shadowshelf._single_key(pdf)
        asset_name = "paper"
        rec = shadowshelf._single_record_for_source(
            pdf.resolve(),
            output_dir=Path(output_dir) if output_dir else None,
            cwd=tmp,
            asset_name=asset_name,
        )
        size, mtime_ns = shadowshelf._source_fingerprint(pdf.resolve())
        rec.update(
            {
                "attachment_key": key,
                "source_size": size,
                "source_mtime_ns": mtime_ns,
                "engine_version": engine,
                "priority": priority,
                "status": "queued",
            }
        )
        shadowshelf._save_single_records(state, {key: rec})
        return cfg, pdf, state, key, rec

    def _pull_args(self, tmp, cfg, *extra):
        return shadowshelf.build_parser().parse_args(
            [
                "single",
                "pull",
                "--config",
                str(cfg),
                "--json",
                *extra,
            ]
        )

    def _engine(self, args):
        shadowshelf._resolve_runtime(args)
        return shadowshelf._engine_fingerprint(args)

    def _remote_job(self, key, rec, engine):
        return {
            "attachment_key": key,
            "state": "done",
            "kind": "single",
            "single": True,
            "engine_version": engine,
            "source_size": rec["source_size"],
            "source_mtime_ns": rec["source_mtime_ns"],
            "assets_zip": f"{key}.assets.zip",
            "source_path": rec["source_path"],
            "output_dir": rec.get("output_dir"),
            "cwd": rec.get("cwd"),
        }

    def _run_pull(self, args, job, *, md="# Hello\n", asset_bytes=b"png"):
        acked = []
        scps = []

        def fake_scp(args_, sources, target, **kwargs):
            remote = sources[0].split(":", 1)[1]
            scps.append((remote, target))
            dest = Path(target)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if remote.endswith(".md"):
                dest.write_text(md, encoding="utf-8")
            elif remote.endswith(".zip"):
                with zipfile.ZipFile(dest, "w") as zf:
                    zf.writestr("fig-p0001-001.png", asset_bytes)
            else:
                raise AssertionError(remote)

        with mock.patch.object(
            shadowshelf, "_remote_mkdirs"
        ), mock.patch.object(
            shadowshelf, "_upload_remote_scripts"
        ), mock.patch.object(
            shadowshelf,
            "_remote_json",
            side_effect=lambda a, cmd, *x, **k: {"jobs": [job]},
        ), mock.patch.object(
            shadowshelf, "_run_scp", side_effect=fake_scp
        ), mock.patch.object(
            shadowshelf, "_remote_ack", side_effect=lambda a, key, drop=False: acked.append((key, drop)) or {}
        ):
            rc, out = capture_stdout(lambda: shadowshelf.cmd_single_pull(args))
        return rc, json.loads(out), acked, scps

    def test_single_pull_next_to_pdf_conflict_and_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg, pdf, state, key, rec = self._setup_single_pull(tmp)
            args = self._pull_args(tmp, cfg)
            engine = self._engine(args)
            job = self._remote_job(key, rec, engine)
            rc, payload, acked, scps = self._run_pull(args, job, md="# Body\n")
            self.assertEqual(rc, 0)
            self.assertEqual(payload["summary"]["pulled"], 1)
            target_md = pdf.parent / "paper.md"
            target_assets = pdf.parent / "assets" / "paper"
            self.assertEqual(target_md.read_text(encoding="utf-8"), "# Body\n")
            self.assertTrue((target_assets / "fig-p0001-001.png").exists())
            self.assertEqual(acked, [(key, False)])
            self.assertEqual(len(scps), 2)

            # Existing output is never silently overwritten.
            target_md.write_text("keep me\n", encoding="utf-8")
            rc, payload, acked, scps = self._run_pull(
                self._pull_args(tmp, cfg), job, md="# New\n"
            )
            self.assertEqual(rc, 0)
            self.assertEqual(payload["summary"]["skipped_conflict"], 1)
            self.assertEqual(target_md.read_text(encoding="utf-8"), "keep me\n")
            self.assertEqual(acked, [])
            self.assertEqual(scps, [])

            # --force overwrites markdown and assets.
            rc, payload, acked, scps = self._run_pull(
                self._pull_args(tmp, cfg, "--force"), job, md="# New\n", asset_bytes=b"new"
            )
            self.assertEqual(rc, 0)
            self.assertEqual(payload["summary"]["pulled"], 1)
            self.assertEqual(target_md.read_text(encoding="utf-8"), "# New\n")
            self.assertEqual((target_assets / "fig-p0001-001.png").read_bytes(), b"new")
            self.assertEqual(acked, [(key, False)])

    def test_single_pull_output_folder_and_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            outdir = tmp / "outdir"
            cfg, pdf, state, key, rec = self._setup_single_pull(tmp, output_dir=outdir)
            args = self._pull_args(tmp, cfg)
            engine = self._engine(args)
            job = self._remote_job(key, rec, engine)
            rc, payload, acked, _ = self._run_pull(args, job, md="# Out\n")
            self.assertEqual(rc, 0)
            self.assertEqual((outdir / "paper.md").read_text(encoding="utf-8"), "# Out\n")
            self.assertTrue((outdir / "assets" / "paper" / "fig-p0001-001.png").exists())
            self.assertFalse((pdf.parent / "paper.md").exists())

            stale_job = dict(job, engine_version="different")
            rc, payload, acked, scps = self._run_pull(
                self._pull_args(tmp, cfg), stale_job
            )
            self.assertEqual(payload["summary"]["skipped_stale"], 1)
            self.assertEqual(acked, [(key, True)])
            self.assertEqual(scps, [])

    def test_single_status_json_and_human(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg, pdf, state, key, rec = self._setup_single_pull(tmp)
            args = self._pull_args(tmp, cfg)
            # status args
            sargs = shadowshelf.build_parser().parse_args(
                ["single", "status", "--config", str(cfg), "--json"]
            )
            engine = self._engine(sargs)
            rjob = {
                "attachment_key": key,
                "state": "running",
                "kind": "single",
                "priority": 100,
                "chunks_done": 1,
                "chunks_total": 2,
                "pages_done": 10,
                "pages_total": 30,
                "queued_at": "2026-01-01T00:00:00+00:00",
            }
            with mock.patch.object(
                shadowshelf,
                "_remote_json",
                return_value={"jobs": [rjob], "generated_at": "2026-12-21T10:00:00+00:00"},
            ):
                rc, out = capture_stdout(lambda: shadowshelf.cmd_single_status(sargs))
            self.assertEqual(rc, 0)
            payload = json.loads(out)
            self.assertEqual(payload["schema"], "shadowshelf-single-status-v1")
            self.assertEqual(payload["server_time"], "2026-12-21T10:00:00+00:00")
            self.assertEqual(payload["summary"]["running"], 1)
            job = payload["jobs"][0]
            self.assertEqual(job["attachment_key"], key)
            self.assertEqual(job["destination_md"], str(pdf.parent / "paper.md"))
            self.assertEqual(job["state"], "running")

            hargs = shadowshelf.build_parser().parse_args(
                ["single", "status", "--config", str(cfg)]
            )
            with mock.patch.object(
                shadowshelf,
                "_remote_json",
                return_value={"jobs": [rjob], "generated_at": "2026-12-21T10:00:00+00:00"},
            ):
                rc, out = capture_stdout(lambda: shadowshelf.cmd_single_status(hargs))
            self.assertEqual(rc, 0)
            self.assertIn("◐", out)
            self.assertIn("paper.pdf", out)
            self.assertIn(str(pdf.parent / "paper.md"), out)
            self.assertIn("server 2026-12-21T10:00:00+00:00", out)

    def test_regular_pull_skips_single_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = write_config(tmp)
            args = shadowshelf.build_parser().parse_args(
                [
                    "pull",
                    "--dispatch-test" if False else "--config",
                    str(cfg),
                    "--zotero-dir",
                    str(tmp / "zotero"),
                    "--quiet",
                ]
            )

            class FakeCon:
                def execute(self, *a, **k):
                    return None

                def commit(self):
                    return None

                def close(self):
                    return None

            snapshot = mock.Mock()
            single_job = {
                "attachment_key": "single-abcdef",
                "state": "done",
                "kind": "single",
                "single": True,
            }
            with mock.patch.object(
                shadowshelf, "_snapshot_zotero_db", return_value=(None, snapshot)
            ), mock.patch.object(
                shadowshelf, "_load_library", return_value=({}, [], [])
            ), mock.patch.object(
                shadowshelf, "_state_connect", return_value=FakeCon()
            ), mock.patch.object(
                shadowshelf, "_state_docs", return_value={}
            ), mock.patch.object(
                shadowshelf, "_remote_json", return_value={"jobs": [single_job]}
            ), mock.patch.object(
                shadowshelf, "_remote_ack"
            ) as ack, mock.patch.object(
                shadowshelf, "_archive_remote_logs", return_value=[]
            ):
                rc = shadowshelf.cmd_pull(args)
            self.assertEqual(rc, 0)
            ack.assert_not_called()
            hist = shadowshelf._read_action_history(tmp / "mirror" / "state")
            self.assertEqual(hist[0]["action"], "pull")
            self.assertEqual(hist[0]["summary"]["remote_done"], 0)


class WatchRenderingAndPerformanceTests(unittest.TestCase):
    def test_status_server_time_json_and_human(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = write_config(tmp)
            remote_status = {
                "generated_at": "2026-12-21T12:34:56+00:00",
                "counts": {"queued": 1, "running": 0, "done": 0, "error": 0},
                "backlog": {},
                "jobs": [],
            }
            with mock.patch.object(
                shadowshelf, "_remote_status_call", return_value=remote_status
            ):
                args = shadowshelf.build_parser().parse_args(
                    ["status", "--json", "--config", str(cfg)]
                )
                rc, out = capture_stdout(lambda: shadowshelf.cmd_status(args))
                self.assertEqual(rc, 0)
                payload = json.loads(out)
                self.assertEqual(payload["server_time"], remote_status["generated_at"])
                self.assertEqual(
                    payload["remote"]["generated_at"], remote_status["generated_at"]
                )
                hargs = shadowshelf.build_parser().parse_args(
                    ["status", "--config", str(cfg)]
                )
                rc, out = capture_stdout(lambda: shadowshelf.cmd_status(hargs))
                self.assertEqual(rc, 0)
                self.assertIn("server 2026-12-21T12:34:56+00:00", out)

    def test_watch_keeps_old_output_until_new_data_ready(self):
        events = []

        class FakeTTY:
            def __init__(self):
                self.parts = []

            def isatty(self):
                return True

            def write(self, text):
                self.parts.append(text)
                if "waiting for queried data" in text:
                    events.append("status-query")
                elif "waiting " in text:
                    events.append("status-wait")
                elif "\x1b[2J\x1b[H" in text:
                    events.append("clear")

            def flush(self):
                pass

        fake_out = FakeTTY()
        calls = {"fetch": 0}

        def fetch():
            calls["fetch"] += 1
            events.append(f"fetch-start-{calls['fetch']}")
            events.append(f"fetch-end-{calls['fetch']}")
            return {"n": calls["fetch"]}

        def render(data):
            events.append("render")
            fake_out.write(f"rendered {data['n']}\n")
            if data["n"] >= 2:
                raise KeyboardInterrupt

        args = shadowshelf.build_parser().parse_args(
            ["status", "--watch", "--watch-interval", "5", "--config", "/nope"]
        )
        with mock.patch.object(shadowshelf.sys, "stdout", fake_out), mock.patch.object(
            shadowshelf.time, "sleep", return_value=None
        ):
            rc = shadowshelf._watch_loop(args, fetch, render)
        self.assertEqual(rc, 0)
        # No clear before the first query completes; second clear happens only
        # after fetch-end-2 (old output stayed visible during fetch-start-2).
        self.assertEqual(
            events[:8],
            [
                "clear",
                "status-query",
                "fetch-start-1",
                "fetch-end-1",
                "render",
                "status-wait",
                "status-query",
                "fetch-start-2",
            ],
        )
        # Second clear only after second fetch completes; no clear while query
        # is in flight after the first render.
        self.assertEqual(events[8:10], ["fetch-end-2", "clear"])
        self.assertEqual(events[10], "render")
        joined = "".join(fake_out.parts)
        self.assertIn("waiting for queried data to come in", joined)
        self.assertIn("until next refresh", joined)

    def test_remote_gpu_status_cache_and_stale_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            ok = mock.Mock(returncode=0, stdout="Test GPU, 8192, 1024, 7168, 42, 3, 50, 60\n")
            with mock.patch.object(
                shadowshelf_remote.subprocess, "run", return_value=ok
            ) as run:
                gpu1 = shadowshelf_remote._gpu_status(root)
                gpu2 = shadowshelf_remote._gpu_status(root)
            self.assertEqual(gpu1["name"], "Test GPU")
            self.assertEqual(gpu1["memory_total_mb"], 8192.0)
            self.assertEqual(gpu2, gpu1)
            self.assertEqual(run.call_count, 1)
            self.assertTrue((root / "logs" / "gpu-status.json").exists())
            with mock.patch.object(
                shadowshelf_remote, "_GPU_CACHE_TTL_SECONDS", 0.0
            ), mock.patch.object(
                shadowshelf_remote.subprocess,
                "run",
                side_effect=shadowshelf_remote.subprocess.TimeoutExpired("nvidia-smi", 2),
            ):
                stale = shadowshelf_remote._gpu_status(root)
            self.assertEqual(stale, gpu1)


class BacklogTests(unittest.TestCase):
    def test_backlog_includes_done_awaiting_pull_until_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "remote"
            shadowshelf_remote._ensure_layout(root)
            incoming = root / "incoming"
            (incoming / "RUN1.pdf").write_bytes(b"%PDF")
            (incoming / "RUN1.json").write_text(
                json.dumps(make_manifest("RUN1", page_count=40)), encoding="utf-8"
            )
            (root / "jobs" / "RUN1").mkdir(parents=True)
            (root / "jobs" / "RUN1" / "status.json").write_text(
                json.dumps(
                    {
                        "attachment_key": "RUN1",
                        "state": "running",
                        "chunks_done": 1,
                        "chunks_total": 2,
                        "pages_done": 20,
                        "pages_total": 40,
                    }
                ),
                encoding="utf-8",
            )
            (root / "out" / "DONE1.json").write_text(
                json.dumps(
                    {
                        "attachment_key": "DONE1",
                        "state": "done",
                        "chunks_done": 1,
                        "chunks_total": 1,
                        "pages_done": 10,
                        "pages_total": 10,
                    }
                ),
                encoding="utf-8",
            )
            (root / "out" / "DONE1.md").write_text("done", encoding="utf-8")
            with mock.patch.object(shadowshelf_remote, "_gpu_status", return_value=None):
                st = shadowshelf_remote._status_obj(root)
            backlog = st["backlog"]
            self.assertEqual(backlog["pages_total"], 50)
            self.assertEqual(backlog["pages_done"], 30)
            self.assertEqual(backlog["pages_remaining"], 20)
            # Pull/ack removes done job from the progress denominator.
            shadowshelf_remote._remove_key_files(root, "DONE1", all_files=False)
            with mock.patch.object(shadowshelf_remote, "_gpu_status", return_value=None):
                st2 = shadowshelf_remote._status_obj(root)
            self.assertEqual(st2["backlog"]["pages_total"], 40)
            self.assertEqual(st2["backlog"]["pages_done"], 20)
            self.assertEqual(st2["backlog"]["pages_remaining"], 20)



class HelpTests(unittest.TestCase):
    def test_help_human_uses_unicode_style_and_color_controls(self):
        with mock.patch.dict(os.environ, {"SHADOWSHELF_COLOR": "never"}):
            rc, out = capture_stdout(lambda: shadowshelf.main(["--help"]))
        self.assertEqual(rc, 0)
        self.assertIn("shadowshelf help", out)
        self.assertIn("▸ Usage", out)
        self.assertIn("▸ Commands", out)
        self.assertIn("● update", out)
        self.assertNotIn("\x1b[", out)
        self.assertNotIn("usage:", out)

        with mock.patch.dict(os.environ, {"SHADOWSHELF_COLOR": "always"}):
            rc, colored = capture_stdout(
                lambda: shadowshelf.main(["help", "single", "push"])
            )
        self.assertEqual(rc, 0)
        self.assertIn("\x1b[", colored)
        self.assertIn("shadowshelf help", colored)
        self.assertIn("single push", colored)
        self.assertIn("▸ Arguments", colored)
        self.assertIn("files ...", colored)
        self.assertIn("--output OUTPUT", colored)
        self.assertIn("Usage", colored)

    def test_help_json_root_and_nested_commands(self):
        rc, out = capture_stdout(lambda: shadowshelf.main(["help", "--json"]))
        self.assertEqual(rc, 0)
        root = json.loads(out)
        self.assertEqual(root["schema"], "shadowshelf-help-v1")
        self.assertEqual(root["path"], [])
        names = [c["name"] for c in root["subcommands"]]
        self.assertIn("update", names)
        self.assertIn("single", names)
        self.assertIn("help", names)
        single = next(c for c in root["subcommands"] if c["name"] == "single")
        self.assertEqual(
            [c["name"] for c in single["subcommands"]], ["push", "status", "pull"]
        )
        self.assertTrue(
            any(opt["flags"] == ["-h", "--help"] for opt in root["options"])
        )

        rc, out2 = capture_stdout(
            lambda: shadowshelf.main(["status", "--help", "--json"])
        )
        self.assertEqual(rc, 0)
        status_help = json.loads(out2)
        self.assertEqual(status_help["path"], ["status"])
        self.assertEqual(status_help["command"], "shadowshelf status")
        self.assertIn(
            "--remote", [opt["flags"][0] for opt in status_help["options"]]
        )

        rc, out3 = capture_stdout(
            lambda: shadowshelf.main(["single", "push", "--help", "--json"])
        )
        self.assertEqual(rc, 0)
        push_help = json.loads(out3)
        self.assertEqual(push_help["path"], ["single", "push"])
        self.assertEqual(push_help["arguments"][0]["name"], "files")
        self.assertTrue(push_help["arguments"][0]["repeatable"])
        option_names = [opt["name"] for opt in push_help["options"]]
        self.assertIn("output", option_names)
        self.assertIn("json", option_names)

        rc, out4 = capture_stdout(
            lambda: shadowshelf.main(["help", "single", "push", "--json"])
        )
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out4)["path"], ["single", "push"])

    def test_parser_help_action_is_styled_too(self):
        parser = shadowshelf.build_parser()
        buf = io.StringIO()
        with mock.patch.dict(
            os.environ, {"SHADOWSHELF_COLOR": "never"}
        ), contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as caught:
                parser.parse_args(["single", "--help"])
        self.assertEqual(caught.exception.code, 0)
        out = buf.getvalue()
        self.assertIn("shadowshelf help  single", out)
        self.assertIn("▸ Commands", out)
        self.assertIn("● push", out)


if __name__ == "__main__":
    unittest.main()
