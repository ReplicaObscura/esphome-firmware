"""End-to-end test of ww_runner.py against a fake trainer and a fake Home Assistant.

    python3 -m unittest training/test_ww_runner.py
"""

import hashlib
import json
from base64 import b64decode
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
WAV = b"RIFF" + b"\x00" * 40  # content doesn't matter to the fake trainer


class FakeTrainer(BaseHTTPRequestHandler):
    state = {}

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):  # noqa: N802
        s = self.state
        if self.path == "/api/samples":
            return self._json({"ok": True})
        if self.path == "/openapi.json":
            return self._json({"paths": {"/api/train": {}, "/api/train_status": {}, "/api/samples": {}}})
        if self.path == "/api/train_status" and "check_lines" in s:
            polls = s["polls"] = s.get("polls", 0) + 1
            lines = s["check_lines"][:polls]
            return self._json({"ok": True, "training": {"running": True, "exit_code": None, "log_lines": lines}})
        if self.path == "/api/train_status":
            polls = s["polls"] = s.get("polls", 0) + 1
            lines = ["Augmenting training (generated)"] if polls < 3 else [
                f"Step {polls * 1000} (nonstreaming): Validation"]
            lines = s.get("extra_lines", []) + lines
            done = polls >= 6
            if done and s.get("fail"):
                return self._json({"ok": True, "training": {"running": False, "exit_code": 999,
                                                            "log_lines": ["gzip: unexpected end of file"]}})
            if done:
                lines.append("Training completed.")
            return self._json({"ok": True, "training": {"running": not done,
                                                        "exit_code": 0 if done else None,
                                                        "log_lines": lines}})
        if self.path == "/api/trained_wake_words/catalog":
            return self._json({"ok": True, "wake_words": [{
                "key": "hey_melody", "model_file": "hey_melody.tflite",
                "json_file": "hey_melody.wake-bundle.json", "calibration_recall": 0.9,
                "calibration_false_accepts_per_hour": 0.1}]})
        if self.path.startswith("/api/trained_wake_words/"):
            b = b"model-bytes-" + self.path.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return None
        return self._json({"detail": "nope"}, 404)

    def do_POST(self):  # noqa: N802
        s = self.state
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        s.setdefault("calls", []).append(self.path)
        if self.path == "/api/upload_captured_audio":
            s["neg_uploads"] = s.get("neg_uploads", 0) + 1
            assert b'name="event_type"' in body
            return self._json({"ok": True, "item": {"saved_as": f"cap_{s['neg_uploads']}.wav", "original_name": "x.wav"}})
        if self.path == "/api/upload_personal_sample":
            s["pos_uploads"] = s.get("pos_uploads", 0) + 1
        return self._json({"ok": True})

    def log_message(self, *a):
        pass


class FakeHA(BaseHTTPRequestHandler):
    events = []

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        ev = json.loads(self.rfile.read(n))
        if ev["event"] == "done" and FakeHA.miss_done > 0:  # HA down or restarting
            FakeHA.miss_done -= 1
            self.send_response(503)
            self.end_headers()
            return
        self.events.append(ev)
        self.send_response(200)
        self.end_headers()
        if ev["event"] == "done" and not FakeHA.no_ack:
            def ack():
                req = urllib.request.Request(ev["ack_url"], method="POST", data=b"{}",
                                             headers={"X-Ack-Token": ev["ack_token"]})
                urllib.request.urlopen(req, timeout=5).read()
            threading.Timer(0.3, ack).start()

    no_ack = False
    miss_done = 0  # answer this many "done" posts with 503

    def log_message(self, *a):
        pass


class FakeB2(BaseHTTPRequestHandler):
    files = {}
    refuse = ()          # key ids Backblaze says 401 to
    authorize_fails = 0  # answer this many authorize calls with 503 first
    list_fails = {}      # prefix -> how many list calls to answer with 503
    uploads_fail = False

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):  # noqa: N802
        base = f"http://127.0.0.1:{self.server.server_port}"
        if self.path.startswith("/b2api/v3/b2_authorize_account"):
            assert self.headers["Authorization"].startswith("Basic ")
            if FakeB2.authorize_fails > 0:
                FakeB2.authorize_fails -= 1
                return self._json({}, 503)
            key_id = b64decode(self.headers["Authorization"][6:]).decode().split(":")[0]
            if key_id in self.refuse:
                return self._json({"code": "unauthorized"}, 401)
            return self._json({"accountId": "acc", "authorizationToken": "tok", "apiInfo": {
                "storageApi": {"apiUrl": base, "downloadUrl": base, "bucketId": "bkt"}}})
        if self.path.startswith("/file/wakeword-cache/"):
            assert self.headers["Authorization"] == "tok"
            name = self.path[len("/file/wakeword-cache/"):]
            b = self.files[name]
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return None
        return self._json({}, 404)

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/upload":
            assert self.headers["Authorization"] == "up-tok"
            assert hashlib.sha1(body).hexdigest() == self.headers["X-Bz-Content-Sha1"]
            self.files[urllib.parse.unquote(self.headers["X-Bz-File-Name"])] = body
            return self._json({"fileId": "f"})
        q = json.loads(body)
        if self.path.endswith("/b2_delete_file_version"):
            assert q["fileId"] == "id:" + q["fileName"]
            self.files.pop(q["fileName"], None)
            return self._json({"fileName": q["fileName"]})
        if self.path.endswith("/b2_get_upload_url") and self.uploads_fail:
            return self._json({}, 503)
        if self.path.endswith("/b2_get_upload_url"):
            base = f"http://127.0.0.1:{self.server.server_port}"
            return self._json({"uploadUrl": base + "/upload", "authorizationToken": "up-tok"})
        assert q["bucketId"] == "bkt" and q["prefix"] in ("hey-melody/", "datasets/", "datasets/_cache/")
        if FakeB2.list_fails.get(q["prefix"], 0) > 0:
            FakeB2.list_fails[q["prefix"]] -= 1
            return self._json({}, 503)
        names = sorted(n for n in self.files if n.startswith(q["prefix"]))
        start = names.index(q["startFileName"]) if q.get("startFileName") else 0
        page = names[start:start + 500]  # small pages to exercise paging
        nxt = names[start + 500] if start + 500 < len(names) else None
        return self._json({"files": [{"fileName": n, "contentLength": len(self.files[n]),
                                      "fileId": "id:" + n, "action": "upload"} for n in page], "nextFileName": nxt})

    def log_message(self, *a):
        pass


def serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class RunnerBase(unittest.TestCase):
    def setUp(self):
        FakeTrainer.state = {}
        FakeHA.events = []
        FakeHA.no_ack, FakeHA.miss_done = False, 0
        FakeB2.files, FakeB2.refuse, FakeB2.authorize_fails = {}, (), 0
        FakeB2.list_fails, FakeB2.uploads_fail = {}, False
        self.trainer, self.ha = serve(FakeTrainer), serve(FakeHA)
        self.tmp = Path(tempfile.mkdtemp())
        root = self.tmp / "b2"
        for d, n in (("takes/positive", 12), ("takes/negative", 8), ("false-wakes", 4), ("", 1200)):
            (root / d).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                (root / d / f"clip_{d.replace('/', '_')}_{i:04d}.wav").write_bytes(WAV)

    def run_runner(self, **extra):
        env = dict(os.environ, GATE="0", TRAINER_URL=f"http://127.0.0.1:{self.trainer.server_port}",
                   HA_WEBHOOK_URL=f"http://127.0.0.1:{self.ha.server_port}/api/webhook/x",
                   DATA_ROOT=str(self.tmp / "b2"), SAMPLES_DIR=str(self.tmp / "samples"),
                   ACK_PORT="18790", POLL_S="0.05", ACK_WAIT_MIN="0.05", DRY_RUN="1",
                   WAIT_DATA_MIN="1", PREFETCH="0", RUNPOD_POD_ID="", RUNPOD_API_KEY="",
                   **{"CACHE": "0", **extra})
        # wait_for_data sleeps 60 s between checks; patch it out for the test
        code = ("import time, runpy; time.sleep = (lambda s, _r=time.sleep: _r(min(s, 0.05)));"
                f"runpy.run_path({str(HERE / 'ww_runner.py')!r}, run_name='__main__')")
        p = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True,
                           text=True, timeout=60)
        return p, [e["event"] for e in FakeHA.events]



class RunnerTest(RunnerBase):
    def test_happy_path_terminates_after_ack(self):
        p, events = self.run_runner()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(events[0], "booted")
        self.assertIn("training_started", events)
        self.assertIn("done", events)
        last = FakeHA.events[-1]
        self.assertEqual((last["event"], last["action"]), ("shutting_down", "terminate"))
        started = next(e for e in FakeHA.events if e["event"] == "training_started")
        self.assertEqual(started["restored_cached_clips"], 1200)
        self.assertEqual(len(list((self.tmp / "samples").glob("*.wav"))), 1200)
        # every real take is either uploaded or held back
        self.assertEqual(started["positives"] + started["negatives"] + len(started["holdout"]), 24)
        self.assertEqual(FakeTrainer.state["neg_uploads"], started["negatives"])
        self.assertEqual(FakeTrainer.state["pos_uploads"], started["positives"])
        done = next(e for e in FakeHA.events if e["event"] == "done")
        self.assertIn("hey_melody.tflite", done["files"])
        self.assertTrue(done["files"]["hey_melody.tflite"]["sha256"])

    def test_attach_follows_running_training(self):
        p, events = self.run_runner(ATTACH="1", RUN_ID="20261217-152257")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("training_started", events)
        self.assertIn("done", events)
        self.assertTrue(all(e["run_id"] == "20261217-152257" for e in FakeHA.events))
        calls = FakeTrainer.state.get("calls", [])
        self.assertNotIn("/api/train", calls)
        self.assertNotIn("/api/start_session", calls)
        self.assertFalse(any("upload" in c for c in calls))

    def test_b2_download_replaces_cloud_sync(self):
        FakeB2.files = {}
        src = self.tmp / "b2"
        for f in src.rglob("*.wav"):
            FakeB2.files["hey-melody/" + str(f.relative_to(src))] = f.read_bytes()
        self.tmp = Path(tempfile.mkdtemp())  # empty DATA_ROOT: everything must come from B2
        b2 = serve(FakeB2)
        p, events = self.run_runner(B2_KEY_ID="kid", B2_APP_KEY="key", PULSE_S="0",
                                    B2_API=f"http://127.0.0.1:{b2.server_port}")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("downloading_data", events)
        # long pulls keep HA's quiet backstop fed
        self.assertTrue(any(e["event"] == "progress" and str(e.get("last_line", "")).startswith("B2 download ")
                            for e in FakeHA.events))
        self.assertNotIn("waiting_for_data", events)
        self.assertEqual(len(list((self.tmp / "b2").rglob("*.wav"))), len(FakeB2.files))
        started = next(e for e in FakeHA.events if e["event"] == "training_started")
        self.assertEqual(started["restored_cached_clips"], 1200)
        self.assertEqual(FakeHA.events[-1]["action"], "terminate")

    def test_dataset_mirror_push_then_pull(self):
        FakeB2.files = {}
        b2 = serve(FakeB2)
        keys = dict(B2_DS_KEY_ID="kid", B2_DS_APP_KEY="key", B2_API=f"http://127.0.0.1:{b2.server_port}")
        ds = self.tmp / "datasets"
        for rel, body in (("chime_16k/a.wav", b"a" * 300), ("fma_16k/sub/b.wav", b"b" * 200),
                          ("downloads/chime_filecount", b"1\n"), ("downloads/chime_home.tar.gz", b"x"),
                          ("chime/raw.48kHz.wav", b"r")):
            (ds / rel).parent.mkdir(parents=True, exist_ok=True)
            (ds / rel).write_bytes(body)
        p, _ = self.run_runner(DATASETS_DIR=str(ds), **keys)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        mirrored = sorted(n for n in FakeB2.files if n.startswith("datasets/"))
        self.assertEqual(mirrored, ["datasets/chime_16k/a.wav", "datasets/downloads/chime_filecount",
                                    "datasets/fma_16k/sub/b.wav"])
        done = next(e for e in FakeHA.events if e["event"] == "done")
        self.assertIn("uploaded 3 files", done["dataset_mirror"])
        # a fresh pod pulls them back before training, and has nothing left to upload
        FakeHA.events = []
        FakeTrainer.state = {}
        fresh = self.tmp / "fresh"
        p, _ = self.run_runner(DATASETS_DIR=str(fresh), **keys)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual((fresh / "fma_16k/sub/b.wav").read_bytes(), b"b" * 200)
        self.assertTrue((fresh / "downloads/chime_filecount").exists())
        done = next(e for e in FakeHA.events if e["event"] == "done")
        self.assertEqual(done["dataset_mirror"], "mirror complete")

    def test_run_cache_push_then_pull(self):
        FakeB2.files = {}
        b2 = serve(FakeB2)
        keys = dict(B2_DS_KEY_ID="kid", B2_DS_APP_KEY="key", B2_API=f"http://127.0.0.1:{b2.server_port}",
                    CACHE="1", CACHE_CHUNK_MB=str(100 / (1 << 20)))  # 100-byte chunks
        root = self.tmp / "pod1"
        files = {"work/wake_word_samples/0.wav": b"s" * 150, "work/wake_word_samples/1.wav": b"t" * 20,
                 "work/wake_word_samples/.generation_manifest.json": b'{"signature": "x"}',
                 "work/wake_word_samples_augmented/.augmentation_version": b"2\n",
                 "work/wake_word_samples_augmented/testing/wakeword_mmap/data.ninja": b"n" * 230,
                 "work/personal_augmented_features/p.npy": b"private",
                 ".venv/bin/python": b"#!py", ".venv/lib/big.so": b"L" * 400,
                 ".recorder-venv/bin/python": b"#!py2"}
        for rel, body in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(body)
        p, _ = self.run_runner(WORK_DIR=str(root / "work"), VENV_ROOT=str(root),
                               DATASETS_DIR=str(self.tmp / "ds1"), **keys)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        cache = sorted(n for n in FakeB2.files if n.startswith("datasets/_cache/"))
        self.assertIn("datasets/_cache/work/wake_word_samples/0.wav.chunk0001", cache)
        self.assertIn("datasets/_cache/venv/.recorder-venv.tar.chunk0000", cache)
        self.assertTrue(any(n.startswith("datasets/_cache/venv/.venv.tar.chunk") for n in cache))
        self.assertFalse(any("personal" in n for n in cache))
        self.assertFalse((root / ".ww-cache").exists())  # tars cleaned up
        done = next(e for e in FakeHA.events if e["event"] == "done")
        self.assertIn("5 sample/feature files cached", done["run_cache"])
        # the noise-set mirror must not pull the cache into the datasets folder
        FakeHA.events, FakeTrainer.state = [], {}
        fresh = self.tmp / "pod2"
        p, _ = self.run_runner(WORK_DIR=str(fresh / "work"), VENV_ROOT=str(fresh),
                               DATASETS_DIR=str(self.tmp / "ds2"), **keys)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse((self.tmp / "ds2" / "_cache").exists())
        for rel, body in files.items():
            if "personal" not in rel:
                self.assertEqual((fresh / rel).read_bytes(), body, rel)
        s0 = (fresh / "work/wake_word_samples/0.wav").stat().st_mtime
        ninja = (fresh / "work/wake_word_samples_augmented/testing/wakeword_mmap/data.ninja").stat().st_mtime
        self.assertLess(s0, ninja)  # so the trainer skips augmentation
        started = next(e for e in FakeHA.events if e["event"] == "training_started")
        self.assertIn("restored venvs ['.recorder-venv', '.venv'], 5 sample/feature files", started["run_cache"])
        self.assertEqual(started["restored_cached_clips"], 0)  # the old clip cache is not linked over it
        # a new sample set replaces the old one in B2
        FakeHA.events, FakeTrainer.state = [], {}
        (fresh / "work/wake_word_samples/1.wav").unlink()
        p, _ = self.run_runner(WORK_DIR=str(fresh / "work"), VENV_ROOT=str(fresh),
                               DATASETS_DIR=str(self.tmp / "ds2"), **keys)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("datasets/_cache/work/wake_word_samples/1.wav", FakeB2.files)
        done = next(e for e in FakeHA.events if e["event"] == "done")
        self.assertIn(".venv already cached", done["run_cache"])

    def test_failed_cache_upload_keeps_the_disk(self):
        # B2 won't take uploads: the model is saved, but the samples exist only on the pod
        FakeB2.uploads_fail = True
        for rel in ("0.wav", ".generation_manifest.json"):
            (self.tmp / "work/wake_word_samples").mkdir(parents=True, exist_ok=True)
            (self.tmp / "work/wake_word_samples" / rel).write_bytes(b"x")
        p, events = self.run_runner(**self.cache_env())
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        done = next(e for e in FakeHA.events if e["event"] == "done")
        self.assertTrue(done["run_cache"].startswith("failed"), done["run_cache"])
        last = FakeHA.events[-1]
        self.assertEqual((last["event"], last["action"]), ("shutting_down", "stop"))
        self.assertIn("cache upload failed", last["reason"])

    def cache_env(self, **extra):
        b2 = serve(FakeB2)
        return {"B2_DS_KEY_ID": "cachekid", "B2_DS_APP_KEY": "key", "CACHE": "1",
                "B2_API": f"http://127.0.0.1:{b2.server_port}", "WORK_DIR": str(self.tmp / "work"),
                "VENV_ROOT": str(self.tmp), "DATASETS_DIR": str(self.tmp / "ds"), **extra}

    def assert_stopped_before_training(self, p, events, words):
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("training_started", events)
        self.assertNotIn("/api/train", FakeTrainer.state.get("calls", []))
        self.assertIn(words, next(e for e in FakeHA.events if e["event"] == "failed")["message"])
        last = FakeHA.events[-1]
        self.assertEqual((last["event"], last["action"]), ("shutting_down", "terminate"))

    def keys_reported(self):
        return next(e["b2_keys"] for e in FakeHA.events if "b2_keys" in e)

    def test_refused_cache_key_stops_before_training(self):
        FakeB2.refuse = ("cachekid",)
        p, events = self.run_runner(B2_KEY_ID="datakid", B2_APP_KEY="key", **self.cache_env())
        self.assert_stopped_before_training(p, events, "refused the key for the saved voices")
        self.assertEqual(self.keys_reported(), {"data": "ok", "cache": "refused"})
        self.assertNotIn("downloading_data", events)

    def test_refused_data_key_stops_before_training(self):
        FakeB2.refuse = ("datakid",)
        p, events = self.run_runner(B2_KEY_ID="datakid", B2_APP_KEY="key", **self.cache_env())
        self.assert_stopped_before_training(p, events, "refused the key for the training data")
        self.assertEqual(self.keys_reported(), {"data": "refused", "cache": "ok"})

    def test_cache_that_cannot_be_restored_stops_before_training(self):
        p, events = self.run_runner(**self.cache_env(B2_API="http://127.0.0.1:9"))
        self.assert_stopped_before_training(p, events, "couldn't restore the saved voices")
        self.assertEqual(self.keys_reported(), {"data": "none", "cache": "unknown"})

    def test_short_outage_is_retried(self):
        FakeB2.authorize_fails = 1
        FakeB2.list_fails = {"datasets/_cache/": 2}
        p, events = self.run_runner(**self.cache_env())
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.keys_reported()["cache"], "unknown")
        self.assertIn("done", events)

    def test_expected_cache_missing_stops_before_training(self):
        p, events = self.run_runner(**self.cache_env(EXPECT_CACHE="1"))
        self.assert_stopped_before_training(p, events, "meant to reuse the saved voices")

    def test_cache_off_on_purpose_ignores_its_key(self):
        FakeB2.refuse = ("cachekid",)
        _, events = self.run_runner(**self.cache_env(CACHE="0"))
        self.assertIn("training_started", events)

    def test_no_ack_stops_instead_of_terminating(self):
        FakeHA.no_ack = True
        _, events = self.run_runner(DONE_RESEND_MIN="0.01")
        self.assertEqual(FakeHA.events[-1]["action"], "stop")
        self.assertGreater(events.count("done"), 1)  # kept asking until ACK_WAIT_MIN

    def test_ha_down_at_the_end_gets_done_again(self):
        FakeHA.miss_done = 3  # every retry of the first "done" fails, as in an HA restart
        p, events = self.run_runner(DONE_RESEND_MIN="0.01")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        done = [e for e in FakeHA.events if e["event"] == "done"]
        self.assertEqual(len(done), 1)
        self.assertGreaterEqual(done[0]["resend"], 1)
        self.assertEqual(FakeHA.events[-1]["action"], "terminate")

    def test_training_without_her_audio_stops_early(self):
        FakeTrainer.state["extra_lines"] = ["ℹ️  No reviewed negative features found at /data/work/x/training"]
        _, events = self.run_runner()
        self.assertIn("failed", events)
        self.assertNotIn("done", events)
        failed = next(e for e in FakeHA.events if e["event"] == "failed")
        self.assertIn("without your negatives", failed["message"])
        self.assertEqual(FakeHA.events[-1]["action"], "stop")

    def test_trainer_failure_reports_and_stops(self):
        FakeTrainer.state["fail"] = True
        _, events = self.run_runner()
        self.assertIn("failed", events)
        self.assertNotIn("done", events)
        self.assertEqual(FakeHA.events[-1]["action"], "stop")


class CheckTest(RunnerBase):
    """CHECK=1: the cache check before a paid GPU run (Lana 2026-12-19)."""

    def run_check(self, lines, **extra):
        FakeTrainer.state["check_lines"] = lines
        FakeB2.files = {}
        b2 = serve(FakeB2)
        model = f"http://127.0.0.1:{self.trainer.server_port}/api/trained_wake_words/hey_melody.tflite"
        return self.run_runner(CHECK="1", CACHE="1", B2_DS_KEY_ID="kid", B2_DS_APP_KEY="key",
                               B2_API=f"http://127.0.0.1:{b2.server_port}", CURRENT_MODEL_URL=model,
                               WORK_DIR=str(self.tmp / "work"), VENV_ROOT=str(self.tmp),
                               GATE_VENV=str(self.tmp / "gate"), **extra)

    def test_pass_terminates_and_never_uploads_the_cache(self):
        (self.tmp / "work/wake_word_samples").mkdir(parents=True)
        (self.tmp / "work/wake_word_samples/0.wav").write_bytes(b"s")  # would be cached by a real run
        p, events = self.run_check(["Healthy training venv found", "Preparing",
                                    "Reusing the matching direct-generated TTS corpus (50000/50000)",
                                    "Augmentation not required",
                                    "✅ Found personal features: /data/work/personal_augmented_features/training",
                                    "Step 100"])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("done", events)
        c = next(e for e in FakeHA.events if e["event"] == "checked")
        self.assertEqual(c["verdict"], "pass", c)
        self.assertTrue(c["samples_reused"] and c["features_reused"] and c["venv_reused"])
        self.assertEqual(c["trainer_api"], ["/api/train", "/api/train_status"])
        self.assertIn("no test set", c["scorecard"]["error"])
        self.assertFalse(any(n.startswith("datasets/_cache/") for n in FakeB2.files))
        last = FakeHA.events[-1]
        self.assertEqual((last["event"], last["action"]), ("shutting_down", "terminate"))
        self.assertIn("/api/train", FakeTrainer.state["calls"])

    def test_regenerating_voices_fails_fast(self):
        p, events = self.run_check(["Preparing", "Generating TTS samples 120/50000"] + ["Generating"] * 50)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        c = next(e for e in FakeHA.events if e["event"] == "checked")
        self.assertEqual(c["verdict"], "fail")
        self.assertFalse(c["samples_reused"])
        self.assertIn("120/50000", c["rebuilding"][0])
        self.assertEqual(FakeHA.events[-1]["action"], "terminate")

    def test_cache_without_her_audio_fails(self):
        p, events = self.run_check(["Healthy training venv found",
                                    "Reusing the matching direct-generated TTS corpus", "Augmentation not required",
                                    "ℹ️  No personal features found at /data/work/personal_augmented_features/training"
                                    " (continuing without personal weighting)", "Step 100"])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        c = next(e for e in FakeHA.events if e["event"] == "checked")
        self.assertEqual(c["verdict"], "fail")
        self.assertEqual(c["missing_own_audio"], ["personal takes"])

    def test_no_answer_in_time_is_unclear(self):
        p, events = self.run_check(["Preparing"] * 5, CHECK_MIN=str(0.5 / 60))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        c = next(e for e in FakeHA.events if e["event"] == "checked")
        self.assertEqual(c["verdict"], "unclear")


class DataTest(RunnerBase):
    def test_room_sound_becomes_negatives_and_test_set_stays_out(self):
        import wave
        root = self.tmp / "b2"
        (root / "noise").mkdir()
        with wave.open(str(root / "noise" / "lana_room-quiet_20261219.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"\x00\x00" * 16000 * 10)  # 10 s -> three 3 s clips, tail dropped
        (root / "test/positive").mkdir(parents=True)
        (root / "test/positive/lana_hey-melody_test_01.wav").write_bytes(WAV)
        p, events = self.run_runner()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        started = next(e for e in FakeHA.events if e["event"] == "training_started")
        self.assertEqual(started["room_sound_clips"], 3)
        self.assertEqual(FakeTrainer.state["neg_uploads"], started["negatives"] + 3)
        self.assertEqual(FakeTrainer.state["pos_uploads"], started["positives"])
        self.assertFalse(any("test" in h for h in started["holdout"]))


V39_SKIP = """if ${AUGMENT} ; then
    python -u "${CLIDIR}/wake_word_sample_augmenter" --data-dir="${DATA_DIR}"
else
    echo "Augmentation not required"
    echo
fi
"""


class PatchTest(unittest.TestCase):
    """The train_wake_word patch that keeps Lana's audio in a cached run (2026-12-21)."""

    def setUp(self):
        sys.path.insert(0, str(HERE))
        import ww_runner
        self.r = ww_runner
        self.script = Path(tempfile.mkdtemp()) / "train_wake_word"
        self.r.TRAIN_SCRIPT = self.script

    def test_patches_the_skip_branch_once(self):
        self.script.write_text(V39_SKIP)
        self.assertEqual(self.r.patch_personal_features(), "patched")
        text = self.script.read_text()
        self.assertIn('--input-dir="${DATA_DIR}/work/.ww_runner_no_generated"', text)
        self.assertIn('rm -rf "${DATA_DIR}/work/personal_augmented_features"', text)
        # the full-augmentation branch is untouched, and the shell still parses
        self.assertEqual(text.count("wake_word_sample_augmenter"), 2)
        subprocess.run(["bash", "-n", str(self.script)], check=True)
        self.assertEqual(self.r.patch_personal_features(), "already patched")

    def test_unknown_trainer_refuses(self):
        self.script.write_text("echo something else\n")
        with self.assertRaises(RuntimeError):
            self.r.patch_personal_features()

    def test_no_script_is_skipped(self):
        self.assertTrue(self.r.patch_personal_features().startswith("skipped"))

    def test_missing_own_audio_only_counts_what_was_uploaded(self):
        lines = ["No personal features found at x", "No reviewed negative features found at y"]
        self.assertEqual(self.r.missing_own_audio(lines, {"positives": 3, "negatives": 0}), ["personal takes"])
        self.assertEqual(self.r.missing_own_audio(lines, {"room_sound_clips": 5}), ["negatives"])
        self.assertEqual(self.r.missing_own_audio(["Found personal features"], {"positives": 3}), [])


class NewManifestTest(unittest.TestCase):
    """The scorecard scores the new model at the cutoff it ships with (2026-12-28)."""

    def setUp(self):
        sys.path.insert(0, str(HERE))
        import ww_runner
        self.r = ww_runner
        self.new = Path(tempfile.mkdtemp()) / "new_x.tflite"
        self.new.write_bytes(b"model")
        self.answers = {
            "hey_melody.wake-bundle.json": json.dumps({"frontend": {}}).encode(),
            "hey_melody.esphome.json": json.dumps({"micro": {"probability_cutoff": 0.99}}).encode(),
        }
        real = self.r.request
        self.addCleanup(setattr, self.r, "request", real)
        self.r.request = lambda m, url, *a, **k: (200, self.answers[url.rsplit("/", 1)[1]])

    def test_picks_the_json_with_a_cutoff(self):
        self.r.new_manifest(self.new, {"hey_melody.tflite": {}, "hey_melody.wake-bundle.json": {},
                                       "hey_melody.esphome.json": {}})
        spec = json.loads(self.new.with_suffix(".json").read_text())
        self.assertEqual(spec["micro"]["probability_cutoff"], 0.99)

    def test_no_manifest_leaves_the_default(self):
        self.r.new_manifest(self.new, {"hey_melody.wake-bundle.json": {}})
        self.assertFalse(self.new.with_suffix(".json").exists())


class VerdictTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(HERE))
        import ww_runner
        self.v = ww_runner.check_verdict

    def test_reuse_line_with_counts_is_not_rebuilding(self):
        v = self.v(["Reusing the matching direct-generated TTS corpus (50000/50000)"])
        self.assertEqual(v["verdict"], "pending")
        self.assertEqual(v["rebuilding"], [])

    def test_augmenting_with_progress_fails(self):
        v = self.v(["Reusing the matching direct-generated TTS corpus", "Augmenting 300/50000"])
        self.assertEqual(v["verdict"], "fail")

    def test_training_steps_mean_features_were_reused(self):
        self.assertEqual(self.v(["Reusing the matching corpus", "Step 500"])["verdict"], "pass")


class FlakyArchive(BaseHTTPRequestHandler):
    """500 first, then cuts off halfway, then honors Range: the CHiME prefetch must still finish."""
    blob = b""
    hits = []

    def do_GET(self):  # noqa: N802
        self.hits.append(self.headers.get("Range"))
        n = len(self.hits)
        if n == 1:
            self.send_response(500)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        body = self.blob[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: len(body) // 2] if n == 2 else body)
        if n == 2:
            self.wfile.flush()
            self.connection.close()

    def log_message(self, *a):
        pass


class PrefetchTest(unittest.TestCase):
    def test_chime_prefetch_retries_and_resumes(self):
        import gzip
        import importlib.util
        import random
        FlakyArchive.blob = gzip.compress(random.Random(1).randbytes(400_000))
        FlakyArchive.hits = []
        srv = serve(FlakyArchive)
        tmp = Path(tempfile.mkdtemp())
        os.environ.update(DATASETS_DIR=str(tmp), PREFETCH_TRIES="4",
                          CHIME_URL=f"http://127.0.0.1:{srv.server_port}/chime_home.tar.gz")
        spec = importlib.util.spec_from_file_location("ww_runner_prefetch", HERE / "ww_runner.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.time.sleep = lambda s: None
        try:
            self.assertIn("3 tries", mod.prefetch_chime())
        finally:
            mod.time.sleep = time.sleep
        final = tmp / "downloads" / "chime_home.tar.gz"
        self.assertEqual(final.read_bytes(), FlakyArchive.blob)
        self.assertTrue(FlakyArchive.hits[2].startswith("bytes="))
        self.assertEqual(mod.prefetch_chime(), "already downloaded")


if __name__ == "__main__":
    unittest.main()
