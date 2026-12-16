"""End-to-end test of ww_runner.py against a fake trainer and a fake Home Assistant.

    python3 -m unittest training/test_ww_runner.py
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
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
        if self.path == "/api/train_status":
            polls = s["polls"] = s.get("polls", 0) + 1
            lines = ["Augmenting training (generated)"] if polls < 3 else [
                f"Step {polls * 1000} (nonstreaming): Validation"]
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
            return self._json({"ok": True, "saved_as": f"cap_{s['neg_uploads']}.wav"})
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

    def log_message(self, *a):
        pass


def serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class RunnerTest(unittest.TestCase):
    def setUp(self):
        FakeTrainer.state = {}
        FakeHA.events = []
        FakeHA.no_ack = False
        self.trainer, self.ha = serve(FakeTrainer), serve(FakeHA)
        self.tmp = Path(tempfile.mkdtemp())
        root = self.tmp / "b2"
        for d, n in (("takes/positive", 12), ("takes/negative", 8), ("false-wakes", 4), ("", 1200)):
            (root / d).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                (root / d / f"clip_{d.replace('/', '_')}_{i:04d}.wav").write_bytes(WAV)

    def run_runner(self):
        env = dict(os.environ, TRAINER_URL=f"http://127.0.0.1:{self.trainer.server_port}",
                   HA_WEBHOOK_URL=f"http://127.0.0.1:{self.ha.server_port}/api/webhook/x",
                   DATA_ROOT=str(self.tmp / "b2"), SAMPLES_DIR=str(self.tmp / "samples"),
                   ACK_PORT="18790", POLL_S="0.05", ACK_WAIT_MIN="0.05", DRY_RUN="1",
                   WAIT_DATA_MIN="1", RUNPOD_POD_ID="", RUNPOD_API_KEY="")
        # wait_for_data sleeps 60 s between checks; patch it out for the test
        code = ("import time, runpy; time.sleep = (lambda s, _r=time.sleep: _r(min(s, 0.05)));"
                f"runpy.run_path({str(HERE / 'ww_runner.py')!r}, run_name='__main__')")
        p = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True,
                           text=True, timeout=60)
        return p, [e["event"] for e in FakeHA.events]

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

    def test_no_ack_stops_instead_of_terminating(self):
        FakeHA.no_ack = True
        _, events = self.run_runner()
        self.assertEqual(FakeHA.events[-1]["action"], "stop")

    def test_trainer_failure_reports_and_stops(self):
        FakeTrainer.state["fail"] = True
        _, events = self.run_runner()
        self.assertIn("failed", events)
        self.assertNotIn("done", events)
        self.assertEqual(FakeHA.events[-1]["action"], "stop")


if __name__ == "__main__":
    unittest.main()
