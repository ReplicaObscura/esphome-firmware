#!/usr/bin/env python3
"""Unattended wake word training run on a RunPod pod.

Runs next to the microWakeWord trainer (ghcr.io/tatertotterson/microwakeword,
"Wake Word Studio", API on 127.0.0.1:8789) and drives it through its HTTP API:

 1. waits for the training data that RunPod Cloud Sync copies from Backblaze B2
    into DATA_ROOT (default /data/b2/hey-melody):
        *.wav at the top          cached synthetic "Hey Melody" clips (optional)
        takes/positive/*.wav      real "Hey Melody" takes (any speaker)
        takes/negative/*.wav      near-miss takes ("Melody", "Hey Mel", ...)
        false-wakes/*.wav         clips the phone marked "Not for you"
 2. restores the cached synthetic clips so the trainer can skip generating them,
 3. starts a session, uploads positives and negatives (holding back about a
    quarter of the real takes for the gate), starts microWakeWord training,
 4. reports progress to a Home Assistant webhook (HA_WEBHOOK_URL),
 5. when training ends, tells Home Assistant where the model files are and
    waits for Home Assistant to confirm it saved them (POST /ack on ACK_PORT),
 6. then terminates the pod. Without a confirmation it stops the pod instead
    (stopped pods keep their disk, so nothing is lost).

Standard library only: the image's system python runs it.

Environment (set in the RunPod template; secrets via RunPod Secrets):
  HA_WEBHOOK_URL   full https URL of the Home Assistant webhook (secret)
  WAKE_PHRASE      default "Hey Melody"
  DATA_ROOT        default /data/b2/hey-melody
  ACK_PORT         default 8790 (expose it as an HTTP port in the template)
  MAX_HOURS        hard cap for the whole run, default 14 (run 4 on 2026-12-17
                   was still generating samples at 8 h)
  ATTACH, RUN_ID   ATTACH=1 follows a training that is already running on this pod
                   (after the first runner died): no setup, no new /api/train.
                   Pass the old RUN_ID to keep Home Assistant on the same run.
  ACK_WAIT_MIN     minutes to wait for Home Assistant's confirmation, default 120
  DONE_RESEND_MIN  resend "done" this often while unconfirmed, default 10, so an HA
                   restart near the end only delays the save (0 = send it once)
  HOLDOUT_EVERY    hold back 1 in N real takes for the gate, default 4 (0 = none)
  DRY_RUN          1 = never stop or terminate the pod (for tests)
  B2_KEY_ID, B2_APP_KEY   read-only Backblaze key (RunPod secrets). When set, the
                   runner downloads B2_BUCKET/B2_PREFIX into DATA_ROOT itself;
                   without them it waits for a manual Cloud Sync copy.
  B2_BUCKET        default wakeword-cache;  B2_PREFIX  default hey-melody/
  B2_DS_KEY_ID, B2_DS_APP_KEY   read-write Backblaze key for the run cache and noise sets.
                   Both keys are tested at boot. A refused key, or a run cache that can't be
                   restored after retries, ends the run before training and terminates the pod
                   (Lana 2026-12-22: never the 30-hour version because a restore failed).
                   CACHE=0 is how to train without the cache on purpose.
  EXPECT_CACHE     1 = the run was priced on cached voices (Home Assistant sets it): also stop
                   when the cache is empty or incomplete
  GATE             0 = skip the held-back comparison
  CURRENT_MODEL_URL  model the new one is compared with in the gate (default:
                   devices/wake_words/hey_melody.tflite on esphome-firmware main)
  CHECK            1 = cache check, no training (Lana 2026-12-19): restore everything from B2,
                   start the trainer like a real run and watch only until its log shows whether it
                   reuses the cached voices and features, then score the current model on the test
                   set and terminate. Never uploads the run cache. Reports "checked".
  CHECK_MIN        minutes after the train request to reach a verdict, default 45
  EVAL_URL, VAD_URL  eval_models.py and microWakeWord's vad.tflite for the gate and the check
  TRAIN_SCRIPT     the trainer's train_wake_word (default /root/mww-scripts/train_wake_word).
                   Patched before training so a cached run still turns Lana's takes and
                   negatives into features (see patch_personal_features).
  RUNPOD_POD_ID, RUNPOD_API_KEY   set by RunPod in every pod

B2 layout the runner reads (under B2_PREFIX): takes/positive, takes/negative, false-wakes and
noise/ (long room-sound recordings, cut into 3 s negatives) go into training; test/ never does.
test/ is the fixed test set (positive, near-miss, false-wakes, noise) eval_models.py scores.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import http.server
import json
import os
import re
import secrets
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

TRAINER = os.environ.get("TRAINER_URL", "http://127.0.0.1:8789")
WEBHOOK = os.environ.get("HA_WEBHOOK_URL", "")
PHRASE = os.environ.get("WAKE_PHRASE", "Hey Melody")
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/data/b2/hey-melody"))
SAMPLES_DIR = Path(os.environ.get("SAMPLES_DIR", "/data/work/wake_word_samples"))
ACK_PORT = int(os.environ.get("ACK_PORT", "8790"))
MAX_HOURS = float(os.environ.get("MAX_HOURS", "14"))
ACK_WAIT_MIN = float(os.environ.get("ACK_WAIT_MIN", "120"))
DONE_RESEND_MIN = float(os.environ.get("DONE_RESEND_MIN", "10"))
HOLDOUT_EVERY = int(os.environ.get("HOLDOUT_EVERY", "4"))
DRY_RUN = os.environ.get("DRY_RUN", "") == "1"
POD_ID = os.environ.get("RUNPOD_POD_ID", "")
# Keys are stripped: a pasted RunPod secret can carry a stray space (Dec 18: B2 401 all run).
API_KEY = os.environ.get("RUNPOD_API_KEY", "").strip()
B2_KEY_ID = os.environ.get("B2_KEY_ID", "").strip()
B2_APP_KEY = os.environ.get("B2_APP_KEY", "").strip()
B2_BUCKET = os.environ.get("B2_BUCKET", "wakeword-cache")
B2_PREFIX = os.environ.get("B2_PREFIX", "hey-melody/")
B2_API = os.environ.get("B2_API", "https://api.backblazeb2.com")
CURRENT_MODEL_URL = os.environ.get(
    "CURRENT_MODEL_URL",
    "https://raw.githubusercontent.com/ReplicaObscura/esphome-firmware/main/devices/wake_words/hey_melody.tflite")
GATE_VENV = Path(os.environ.get("GATE_VENV", "/data/gate-venv"))
GATE = os.environ.get("GATE", "1") != "0"
POLL_S = float(os.environ.get("POLL_S", "60"))
WAIT_DATA_MIN = float(os.environ.get("WAIT_DATA_MIN", "120"))
# The trainer fetches CHiME-Home with one plain curl from archive.org; that killed runs 2 and 3.
DATASETS_DIR = Path(os.environ.get("DATASETS_DIR", "/data/training_datasets"))
CHIME_URL = os.environ.get("CHIME_URL", "https://archive.org/download/chime-home/chime_home.tar.gz")
PREFETCH = os.environ.get("PREFETCH", "1") != "0"
PREFETCH_TRIES = int(os.environ.get("PREFETCH_TRIES", "8"))
# B2 mirror of the trainer's converted noise sets (*_16k folders + their filecount files), so a run
# skips the AudioSet/FMA/CHiME download and conversion. Needs a key that can list/read/write DS_PREFIX.
DS_KEY_ID = os.environ.get("B2_DS_KEY_ID", "").strip()
DS_APP_KEY = os.environ.get("B2_DS_APP_KEY", "").strip()
DS_PREFIX = os.environ.get("B2_DS_PREFIX", "datasets/")
DS_UPLOAD_WAIT_MIN = float(os.environ.get("DS_UPLOAD_WAIT_MIN", "90"))
# Run cache, same key, under DS_PREFIX + "_cache/": what a fresh pod otherwise rebuilds for hours.
# The trainer reuses each piece when it finds it: a healthy /data/.venv (skips the 40-80 min
# setup), wake_word_samples/ with a .generation_manifest.json whose signature and wav count match
# (skips 5-18 h of TTS), and wake_word_samples_augmented/ with .augmentation_version that is
# newer than wake_word_samples/0.wav (skips 1.5-4 h of augmentation).
CACHE = os.environ.get("CACHE", "1") != "0"
CACHE_PREFIX = DS_PREFIX + "_cache/"
EXPECT_CACHE = os.environ.get("EXPECT_CACHE", "") == "1"
B2_RETRY_WAITS = (60, 180, 600)  # seconds between tries of a whole B2 pull; finished files are kept
WORK_DIR = Path(os.environ.get("WORK_DIR", "/data/work"))
VENV_ROOT = Path(os.environ.get("VENV_ROOT", "/data"))
CACHE_VENVS = [d for d in os.environ.get("CACHE_VENVS", ".venv,.recorder-venv").split(",") if d]
CACHE_CHUNK = int(float(os.environ.get("CACHE_CHUNK_MB", "256")) * (1 << 20))
ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".zip", ".part")

RUN_ID = os.environ.get("RUN_ID") or time.strftime("%Y%m%d-%H%M%S", time.gmtime())
# ATTACH=1: a training run is already going on this pod (an earlier runner died or was
# stopped). Skip setup and the train request; just follow it, save the model and stop.
ATTACH = os.environ.get("ATTACH", "") == "1"
CHECK = os.environ.get("CHECK", "") == "1"
CHECK_MIN = float(os.environ.get("CHECK_MIN", "45"))
RAW = "https://raw.githubusercontent.com/ReplicaObscura/esphome-firmware/main/"
EVAL_URL = os.environ.get("EVAL_URL", RAW + "training/eval_models.py")
VAD_URL = os.environ.get("VAD_URL", "https://raw.githubusercontent.com/esphome/micro-wake-word-models/main/models/v2/vad")
NOISE_CLIP_S = 3
TRAIN_SCRIPT = Path(os.environ.get("TRAIN_SCRIPT", "/root/mww-scripts/train_wake_word"))
STARTED = time.monotonic()
ACK_TOKEN = secrets.token_urlsafe(24)
ACKED = threading.Event()


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def proxy_url(port: int) -> str:
    return f"https://{POD_ID}-{port}.proxy.runpod.net" if POD_ID else f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------- HTTP helpers
def request(method: str, url: str, body: bytes | None = None, headers: dict | None = None,
         timeout: float = 60) -> tuple[int, bytes]:
    # A plain User-Agent: some edge proxies refuse urllib's default one.
    req = urllib.request.Request(url, data=body, method=method,
                                 headers={"User-Agent": "melody-ww-runner/1", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def api(method: str, path: str, payload: dict | None = None, timeout: float = 60) -> dict:
    body = json.dumps(payload).encode() if payload is not None else None
    hdr = {"Content-Type": "application/json"} if body is not None else {}
    code, data = request(method, TRAINER + path, body, hdr, timeout)
    try:
        out = json.loads(data or b"{}")
    except ValueError:
        out = {"raw": data[:300].decode("utf-8", "replace")}
    if code >= 400:
        raise RuntimeError(f"{method} {path} -> {code}: {str(out)[:300]}")
    return out


def upload(path: str, fields: dict, file: Path) -> dict:
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{file.name}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode() + file.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    code, data = request("POST", TRAINER + path, b"".join(parts),
                      {"Content-Type": f"multipart/form-data; boundary={boundary}"}, 120)
    if code >= 400:
        raise RuntimeError(f"upload {file.name} -> {code}: {data[:200]!r}")
    return json.loads(data or b"{}")


def report(event: str, **data) -> None:
    """Tell Home Assistant. Never fatal: a run keeps going if HA is unreachable."""
    payload = {"event": event, "run_id": RUN_ID, "pod_id": POD_ID, "phrase": PHRASE,
               "elapsed_min": round((time.monotonic() - STARTED) / 60), **data}
    log(f"report {event}: {json.dumps(data)[:200]}")
    if not WEBHOOK:
        return
    for attempt in range(3):
        try:
            code, _ = request("POST", WEBHOOK, json.dumps(payload).encode(),
                           {"Content-Type": "application/json"}, 20)
            if code < 400:
                return
            log(f"webhook answered HTTP {code}")
        except Exception as e:  # noqa: BLE001
            log(f"webhook failed: {e}")
        time.sleep(5 * (attempt + 1))


# ------------------------------------------------------------- pod lifecycle
def pod_action(action: str) -> bool:
    """action = 'stop' or 'terminate'. Uses the pod's own scoped key."""
    if DRY_RUN or not (POD_ID and API_KEY):
        log(f"(dry run / no pod) would {action} pod {POD_ID}")
        return True
    auth = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    attempts = {
        "stop": [("POST", f"https://api.runpod.io/v2/pods/{POD_ID}/action", b'{"action":"stop"}'),
                 ("POST", f"https://rest.runpod.io/v1/pods/{POD_ID}/stop", None)],
        "terminate": [("DELETE", f"https://api.runpod.io/v2/pods/{POD_ID}", None),
                      ("DELETE", f"https://rest.runpod.io/v1/pods/{POD_ID}", None)],
    }[action]
    for method, url, body in attempts:
        try:
            code, data = request(method, url, body, auth, 30)
            log(f"{action} via {url}: {code} {data[:120]!r}")
            if code < 300:
                return True
        except Exception as e:  # noqa: BLE001
            log(f"{action} via {url} failed: {e}")
    return False


def finish(ok_to_terminate: bool, why: str) -> None:
    """Terminate after a confirmed save; otherwise stop (keeps the disk)."""
    action = "terminate" if ok_to_terminate else "stop"
    report("shutting_down", action=action, reason=why)
    if not pod_action(action):
        report("shutdown_failed", action=action,
               message="The pod could not stop itself. Stop it in the RunPod console.")
    sys.exit(0)


class AckHandler(http.server.BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        self._send(200, {"ok": True, "run_id": RUN_ID, "acked": ACKED.is_set()})

    def do_POST(self):  # noqa: N802
        if self.path.split("?")[0] == "/ack" and secrets.compare_digest(
                self.headers.get("X-Ack-Token", ""), ACK_TOKEN):
            ACKED.set()
            self._send(200, {"ok": True})
        else:
            self._send(403, {"ok": False})

    def log_message(self, *a):  # keep the token out of logs
        pass


def start_ack_server() -> None:
    srv = http.server.ThreadingHTTPServer(("0.0.0.0", ACK_PORT), AckHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


# ------------------------------------------------------------------ the run
def wavs(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("*.wav") if p.is_file()) if d.is_dir() else []


def gzip_ok(path: Path) -> bool:
    try:
        return subprocess.run(["gzip", "-t", str(path)], capture_output=True, timeout=3600).returncode == 0
    except FileNotFoundError:
        try:
            with gzip.open(path, "rb") as f:
                while f.read(1 << 20):
                    pass
            return True
        except (OSError, EOFError):
            return False


def prefetch_chime() -> str:
    """Put CHiME-Home where the trainer's setup_chime looks (downloads/chime_home.tar.gz) so it
    skips its own single-shot curl. Resumes a cut-off download and retries with backoff."""
    if any((DATASETS_DIR / "chime_16k").glob("*.wav")):
        return "already converted"
    dl = DATASETS_DIR / "downloads"
    final = dl / "chime_home.tar.gz"
    if final.exists():
        if gzip_ok(final):
            return "already downloaded"
        final.unlink()
    dl.mkdir(parents=True, exist_ok=True)
    part = dl / "chime_home.tar.gz.part"
    last = ""
    for attempt in range(PREFETCH_TRIES):
        if attempt:
            time.sleep(min(300, 15 * 2 ** (attempt - 1)))
        have = part.stat().st_size if part.exists() else 0
        hdr = {"User-Agent": "melody-ww-runner/1"}
        if have:
            hdr["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(CHIME_URL, headers=hdr), timeout=120) as r:
                want = int(r.headers.get("Content-Length") or -1)
                got = 0
                with open(part, "ab" if have and r.status == 206 else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
                if 0 <= got < want:  # read(n) returns short instead of raising when the server hangs up
                    raise http.client.IncompleteRead(b"", want - got)
        except urllib.error.HTTPError as e:
            if not (e.code == 416 and have):  # 416 with a part = nothing left to fetch
                last = f"HTTP {e.code}"
                log(f"CHiME try {attempt + 1}: {last}")
                continue
        except (OSError, http.client.HTTPException) as e:  # cut off: keep the part, resume next try
            last = f"{type(e).__name__}: {e}"[:200]
            log(f"CHiME try {attempt + 1}: {last} ({part.stat().st_size if part.exists() else 0} bytes so far)")
            continue
        if gzip_ok(part):
            part.replace(final)
            return f"downloaded ({final.stat().st_size >> 20} MB, {attempt + 1} tries)"
        last = "archive failed gzip -t"
        log(f"CHiME try {attempt + 1}: {last}; starting over")
        part.unlink()
    raise RuntimeError(f"CHiME-Home download failed after {PREFETCH_TRIES} tries ({last})")


def wait_for_trainer() -> None:
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        try:
            api("GET", "/api/samples", timeout=10)
            return
        except Exception:  # noqa: BLE001
            time.sleep(15)
    raise RuntimeError("trainer API never came up")


def wait_for_data() -> None:
    """Cloud Sync writes files over a while; wait until the folder stops growing."""
    report("waiting_for_data", folder=str(DATA_ROOT),
           message=f"Waiting for RunPod Cloud Sync to copy the B2 folder into {DATA_ROOT}.")
    deadline = time.monotonic() + WAIT_DATA_MIN * 60
    last, stable = -1, 0
    while time.monotonic() < deadline:
        n = sum(1 for _ in DATA_ROOT.rglob("*")) if DATA_ROOT.is_dir() else 0
        if len(wavs(DATA_ROOT / "takes/positive")) >= 10 and n == last:
            stable += 1
            if stable >= 3:
                return
        else:
            stable = 0
        last = n
        time.sleep(60)
    raise RuntimeError(f"no training data in {DATA_ROOT}/takes/positive after {WAIT_DATA_MIN:.0f} min")


class SetupFailed(RuntimeError):
    """The run ended before training: nothing on this pod is worth keeping."""


class KeyRefused(RuntimeError):
    """Backblaze answered and said no to the key itself (not an outage)."""


def b2_session(key_id: str, app_key: str) -> dict:
    basic = b64encode(f"{key_id}:{app_key}".encode()).decode()
    code, body = request("GET", f"{B2_API}/b2api/v3/b2_authorize_account",
                         headers={"Authorization": f"Basic {basic}"}, timeout=30)
    if code == 401:
        raise KeyRefused("Backblaze refused the key (401)")
    if code != 200:
        raise RuntimeError(f"B2 authorize failed ({code})")
    auth = json.loads(body)
    sess = {"api_url": auth["apiInfo"]["storageApi"]["apiUrl"],
            "dl_url": auth["apiInfo"]["storageApi"]["downloadUrl"],
            "token": auth["authorizationToken"],
            "bucket_id": auth["apiInfo"]["storageApi"].get("bucketId")}
    if not sess["bucket_id"]:
        code, body = request("POST", f"{sess['api_url']}/b2api/v3/b2_list_buckets",
                             json.dumps({"accountId": auth["accountId"], "bucketName": B2_BUCKET}).encode(),
                             {"Authorization": sess["token"], "Content-Type": "application/json"}, 30)
        buckets = json.loads(body).get("buckets") or []
        if code != 200 or not buckets:
            raise RuntimeError(f"B2 bucket {B2_BUCKET} not visible to this key ({code})")
        sess["bucket_id"] = buckets[0]["bucketId"]
    return sess


def b2_list(sess: dict, prefix: str, ids: dict | None = None) -> list[tuple[str, int]]:
    hdr = {"Authorization": sess["token"], "Content-Type": "application/json"}
    names, start = [], None
    while True:
        q = {"bucketId": sess["bucket_id"], "prefix": prefix, "maxFileCount": 10000}
        if start:
            q["startFileName"] = start
        code, body = request("POST", f"{sess['api_url']}/b2api/v3/b2_list_file_names",
                             json.dumps(q).encode(), hdr, 60)
        if code != 200:
            raise RuntimeError(f"B2 list failed ({code}): {body[:200]!r}")
        page = json.loads(body)
        for f in page["files"]:
            if f.get("action", "upload") == "upload":
                names.append((f["fileName"], f.get("contentLength", -1)))
                if ids is not None:
                    ids[f["fileName"]] = f.get("fileId", "")
        start = page.get("nextFileName")
        if not start:
            return names


PULSE_S = int(os.environ.get("PULSE_S", "600"))  # a long B2 pull reports this often, so HA's 90-minute quiet backstop never fires mid-download


def b2_fetch_all(sess: dict, names: list[tuple[str, int]], prefix: str, dest: Path) -> int:
    token, dl_url = sess["token"], sess["dl_url"]
    lock, state = threading.Lock(), {"done": 0, "bytes": 0, "last": time.monotonic()}
    total_gb = sum(size for _, size in names) / 1e9

    def pulse(size: int) -> None:
        with lock:
            state["done"] += 1
            state["bytes"] += size
            if time.monotonic() - state["last"] < PULSE_S:
                return
            state["last"] = time.monotonic()
            line = f"B2 download {state['done']}/{len(names)} files, {state['bytes'] / 1e9:.1f} of {total_gb:.1f} GB"
        report("progress", phase="datasets", last_line=line)

    def fetch(item):
        name, size = item
        rel = name[len(prefix):]
        if not rel or rel.endswith("/") or ".." in rel.split("/"):
            return 0
        dst = dest / rel
        if dst.exists() and dst.stat().st_size == size:
            pulse(size)
            return 0
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{dl_url}/file/{B2_BUCKET}/" + urllib.parse.quote(name)
        for attempt in range(4):
            try:
                code, data = request("GET", url, headers={"Authorization": token}, timeout=120)
            except (OSError, http.client.HTTPException) as e:  # one dropped connection isn't fatal
                code, data = type(e).__name__, b""
            if code == 200:
                tmp = dst.with_suffix(dst.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(dst)
                pulse(size)
                return 1
            time.sleep(2 ** attempt)
        raise RuntimeError(f"B2 download failed for {name} ({code})")

    with ThreadPoolExecutor(32) as pool:
        return sum(pool.map(fetch, names))


def b2_download() -> int:
    """Copy B2_BUCKET/B2_PREFIX* into DATA_ROOT with the pod's read-only key."""
    sess = b2_session(B2_KEY_ID, B2_APP_KEY)
    names = b2_list(sess, B2_PREFIX)
    report("downloading_data", files=len(names))
    got = b2_fetch_all(sess, names, B2_PREFIX, DATA_ROOT)
    if len(wavs(DATA_ROOT / "takes/positive")) < 10:
        raise SetupFailed(f"B2 {B2_BUCKET}/{B2_PREFIX}takes/positive has fewer than 10 takes")
    return got


def check_keys() -> None:
    """Test both Backblaze keys before anything slow. Home Assistant raises or clears a repair per
    key from b2_keys. Only a refusal ends the run; an outage is left to the pulls, which retry."""
    keys = {}
    for name, key_id, app_key in (("data", B2_KEY_ID, B2_APP_KEY), ("cache", DS_KEY_ID, DS_APP_KEY)):
        if not (key_id and app_key):
            keys[name] = "none"
            continue
        try:
            b2_session(key_id, app_key)
            keys[name] = "ok"
        except KeyRefused:
            keys[name] = "refused"
        except Exception as e:  # noqa: BLE001
            log(f"B2 {name} key: no answer ({e})")
            keys[name] = "unknown"
    report("progress", phase="datasets", last_line="Checked the Backblaze keys", b2_keys=keys)
    what = [label for name, label in (("data", "training data"), ("cache", "saved voices"))
            if keys[name] == "refused" and (name == "data" or CACHE)]
    if what:
        raise SetupFailed(f"Backblaze refused the key for the {' and the key for the '.join(what)}, "
                          "so I stopped before training")


def b2_retry(what: str, pull):
    """Run a whole B2 pull, trying again after a wait; SetupFailed when it can't be done."""
    for wait in (*B2_RETRY_WAITS, None):
        try:
            return pull()
        except SetupFailed:
            raise
        except Exception as e:  # noqa: BLE001
            log(f"{what}: {e}")
            if wait is None or isinstance(e, KeyRefused):
                raise SetupFailed(f"I couldn't restore the {what} from Backblaze ({str(e)[:200]}), "
                                  "so I stopped before training") from e
            report("progress", phase="datasets", last_line=f"Restoring the {what} failed, trying again in {wait} s")
            time.sleep(wait)


def voices_ready() -> bool:
    """The generated samples and their features are on disk, finished."""
    return ((WORK_DIR / "wake_word_samples" / ".generation_manifest.json").is_file()
            and (WORK_DIR / "wake_word_samples_augmented" / ".augmentation_version").is_file())


def mirror_files() -> dict[str, Path]:
    """What the mirror holds: every file in the trainer's *_16k folders plus the small files in
    downloads/ (the filecounts its setup scripts compare against). Never the raw archives."""
    out = {}
    if not DATASETS_DIR.is_dir():
        return out
    for d in sorted(DATASETS_DIR.glob("*_16k")):
        for f in d.rglob("*"):
            if f.is_file():
                out[str(f.relative_to(DATASETS_DIR))] = f
    for f in (DATASETS_DIR / "downloads").glob("*"):
        if f.is_file() and not f.name.endswith(ARCHIVE_SUFFIXES) and f.stat().st_size < 1 << 20:
            out[str(f.relative_to(DATASETS_DIR))] = f
    return out


def mirror_pull() -> int:
    """Before training: fill DATASETS_DIR from the B2 mirror, so the trainer skips its downloads."""
    if not (DS_KEY_ID and DS_APP_KEY):
        return 0
    sess = b2_session(DS_KEY_ID, DS_APP_KEY)
    names = [n for n in b2_list(sess, DS_PREFIX) if not n[0].startswith(CACHE_PREFIX)]
    if not names:
        return 0
    report("progress", phase="datasets", last_line=f"Pulling {len(names)} noise-set files from the B2 mirror")
    return b2_fetch_all(sess, names, DS_PREFIX, DATASETS_DIR)


def b2_upload_url(sess: dict) -> tuple[str, str]:
    code, body = request("POST", f"{sess['api_url']}/b2api/v3/b2_get_upload_url",
                         json.dumps({"bucketId": sess["bucket_id"]}).encode(),
                         {"Authorization": sess["token"], "Content-Type": "application/json"}, 30)
    if code != 200:
        raise RuntimeError(f"B2 get_upload_url failed ({code}): {body[:200]!r}")
    u = json.loads(body)
    return u["uploadUrl"], u["authorizationToken"]


def mirror_push() -> str:
    """After the trainer has its noise sets: upload what the B2 mirror is missing."""
    sess = b2_session(DS_KEY_ID, DS_APP_KEY)
    have = dict(b2_list(sess, DS_PREFIX))
    todo = [(rel, f) for rel, f in mirror_files().items() if have.get(DS_PREFIX + rel) != f.stat().st_size]
    if not todo:
        return "mirror complete"
    slot = threading.local()

    def push(item):
        rel, f = item
        data = f.read_bytes()
        for attempt in range(5):
            if not getattr(slot, "url", None):
                slot.url, slot.tok = b2_upload_url(sess)
            code, body = request("POST", slot.url, data, {
                "Authorization": slot.tok, "X-Bz-File-Name": urllib.parse.quote(DS_PREFIX + rel),
                "Content-Type": "b2/x-auto", "X-Bz-Content-Sha1": hashlib.sha1(data).hexdigest()}, 300)
            if code == 200:
                return len(data)
            slot.url = None  # B2 says: on any failure, get a fresh upload URL
            time.sleep(2 ** attempt)
        raise RuntimeError(f"B2 upload failed for {rel} ({code}): {body[:200]!r}")

    with ThreadPoolExecutor(16) as pool:
        sent = sum(pool.map(push, todo))
    return f"uploaded {len(todo)} files ({sent >> 20} MB)"


class MirrorUpload(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.result = "not run"

    def run(self):
        try:
            self.result = mirror_push()
        except Exception as e:  # noqa: BLE001  never fatal: the model matters more than the mirror
            self.result = f"failed: {e}"[:300]
        log(f"dataset mirror: {self.result}")


UPLOADER: MirrorUpload | None = None


def mirror_wait() -> str | None:
    if UPLOADER is None:
        return None
    UPLOADER.join(DS_UPLOAD_WAIT_MIN * 60)
    return UPLOADER.result if not UPLOADER.is_alive() else "still uploading when the run ended"


def cache_work_files() -> dict[str, Path]:
    """Generated samples and their augmented features, only when the trainer finished them."""
    out = {}
    samples, aug = WORK_DIR / "wake_word_samples", WORK_DIR / "wake_word_samples_augmented"
    if not (samples / ".generation_manifest.json").is_file():
        return out
    dirs = [samples] + ([aug] if (aug / ".augmentation_version").is_file() else [])
    for d in dirs:
        for f in d.rglob("*"):
            if f.is_file():
                out["work/" + str(f.relative_to(WORK_DIR))] = f
    return out


def cache_objects(rel: str, f: Path) -> list[tuple[str, Path, int, int]]:
    """(object name, file, offset, length): big files go up in CACHE_CHUNK pieces."""
    size = f.stat().st_size
    if size <= CACHE_CHUNK:
        return [(CACHE_PREFIX + rel, f, 0, size)]
    return [(f"{CACHE_PREFIX}{rel}.chunk{i:04d}", f, off, min(CACHE_CHUNK, size - off))
            for i, off in enumerate(range(0, size, CACHE_CHUNK))]


def b2_put_all(sess: dict, items: list[tuple[str, Path, int, int]], threads: int = 8) -> int:
    slot = threading.local()

    def put(item):
        name, f, off, length = item
        with open(f, "rb") as fh:
            fh.seek(off)
            data = fh.read(length)
        for attempt in range(5):
            if not getattr(slot, "url", None):
                slot.url, slot.tok = b2_upload_url(sess)
            try:
                code, body = request("POST", slot.url, data, {
                    "Authorization": slot.tok, "X-Bz-File-Name": urllib.parse.quote(name),
                    "Content-Type": "b2/x-auto", "X-Bz-Content-Sha1": hashlib.sha1(data).hexdigest()}, 600)
            except OSError as e:
                code, body = 0, str(e).encode()
            if code == 200:
                return len(data)
            slot.url = None
            time.sleep(2 ** attempt)
        raise RuntimeError(f"B2 upload failed for {name} ({code}): {body[:200]!r}")

    with ThreadPoolExecutor(threads) as pool:
        return sum(pool.map(put, items))


def cache_push() -> str:
    """After training: save what the next pod would otherwise rebuild. Never fatal."""
    if not (CACHE and DS_KEY_ID and DS_APP_KEY):
        return "off"
    sess = b2_session(DS_KEY_ID, DS_APP_KEY)
    ids: dict = {}
    have = dict(b2_list(sess, CACHE_PREFIX, ids))
    items, tars, notes = [], [], []
    work = cache_work_files()
    for rel, f in work.items():
        items += cache_objects(rel, f)
    stage = VENV_ROOT / ".ww-cache"
    for name in CACHE_VENVS:
        src = VENV_ROOT / name
        key = f"{CACHE_PREFIX}venv/{name}.tar"
        if not (src / "bin" / "python").exists():
            continue
        if any(n == key or n.startswith(key + ".chunk") for n in have):
            notes.append(f"{name} already cached")
            continue
        stage.mkdir(parents=True, exist_ok=True)
        tar = stage / f"{name}.tar"
        subprocess.run(["tar", "-cf", str(tar), "-C", str(VENV_ROOT), name], check=True, timeout=7200)
        tars.append(tar)
        items += cache_objects(f"venv/{name}.tar", tar)
    try:
        todo = [it for it in items if have.get(it[0]) != it[3]]
        sent = b2_put_all(sess, todo) if todo else 0
    finally:
        for t in tars:
            t.unlink(missing_ok=True)
        shutil.rmtree(stage, ignore_errors=True)
    # A new sample set replaces the old one: stale work/ objects would break the wav count.
    keep = {it[0] for it in items}
    stale = [n for n in have if n.startswith(CACHE_PREFIX + "work/") and n not in keep] if work else []
    for n in stale:
        request("POST", f"{sess['api_url']}/b2api/v3/b2_delete_file_version",
                json.dumps({"fileName": n, "fileId": ids.get(n, "")}).encode(),
                {"Authorization": sess["token"], "Content-Type": "application/json"}, 30)
    notes.insert(0, f"uploaded {len(todo)} objects ({sent >> 20} MB), {len(work)} sample/feature files cached")
    if stale:
        notes.append(f"removed {len(stale)} stale")
    return "; ".join(notes)


def cache_pull() -> str:
    """Before training: put the cached venvs, samples and features back where the trainer looks."""
    if not (CACHE and DS_KEY_ID and DS_APP_KEY):
        return "off"
    sess = b2_session(DS_KEY_ID, DS_APP_KEY)
    names = b2_list(sess, CACHE_PREFIX)
    if not names:
        return "empty"
    want = []
    venvs = {n[len(CACHE_PREFIX) + 5:].split(".tar")[0] for n, _ in names if n.startswith(CACHE_PREFIX + "venv/")}
    venvs = {v for v in venvs if not (VENV_ROOT / v / "bin" / "python").exists()}
    have_work = (WORK_DIR / "wake_word_samples" / ".generation_manifest.json").is_file()
    for n, size in names:
        rel = n[len(CACHE_PREFIX):]
        if rel.startswith("venv/") and rel[5:].split(".tar")[0] in venvs:
            want.append((n, size))
        elif rel.startswith("work/") and not have_work:
            want.append((n, size))
    if not want:
        return "nothing to restore"
    report("progress", phase="datasets", last_line=f"Restoring {len(want)} cached files from B2")
    stage = VENV_ROOT / ".ww-cache"
    b2_fetch_all(sess, want, CACHE_PREFIX, stage)
    # glue chunked files back together
    chunks: dict[Path, list[Path]] = {}
    for p in stage.rglob("*.chunk[0-9][0-9][0-9][0-9]"):
        chunks.setdefault(p.with_name(p.name.rsplit(".chunk", 1)[0]), []).append(p)
    for dst, parts in chunks.items():
        with open(dst, "wb") as out:
            for part in sorted(parts):
                with open(part, "rb") as fh:
                    shutil.copyfileobj(fh, out, 16 << 20)
                part.unlink()
    notes = []
    for v in sorted(venvs):
        tar = stage / "venv" / f"{v}.tar"
        if tar.is_file():
            try:
                subprocess.run(["tar", "-xf", str(tar), "-C", str(VENV_ROOT)], check=True, timeout=7200)
            except Exception:
                shutil.rmtree(VENV_ROOT / v, ignore_errors=True)  # half a venv would look restored on a retry
                raise
            tar.unlink()
            notes.append(v)
    restored = 0
    if (stage / "work").is_dir():
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        for d in sorted((stage / "work").iterdir()):
            dst = WORK_DIR / d.name
            if dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            d.replace(dst)
            restored += sum(1 for f in dst.rglob("*") if f.is_file())
        # the trainer re-augments when wake_word_samples/0.wav is newer than the features
        old, new = time.time() - 3600, time.time()
        for f in (WORK_DIR / "wake_word_samples").rglob("*"):
            os.utime(f, (old, old))
        for f in (WORK_DIR / "wake_word_samples_augmented").rglob("*"):
            os.utime(f, (new, new))
    shutil.rmtree(stage, ignore_errors=True)
    return f"restored venvs {notes or 'none'}, {restored} sample/feature files"


def restore_cache() -> int:
    cached = wavs(DATA_ROOT)
    if len(cached) < 1000 or len(wavs(SAMPLES_DIR)) >= 1000:
        return 0
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for p in cached:
        dst = SAMPLES_DIR / p.name
        if not dst.exists():
            try:
                os.link(p, dst)
            except OSError:
                shutil.copy2(p, dst)
    return len(cached)


def held_out(p: Path) -> bool:
    if HOLDOUT_EVERY <= 0:
        return False
    return int(hashlib.sha1(p.name.encode()).hexdigest(), 16) % HOLDOUT_EVERY == 0


def noise_clips() -> list[Path]:
    """Room sound (noise/*.wav, minutes long) cut into NOISE_CLIP_S pieces the trainer takes as negatives."""
    import wave
    out_dir = DATA_ROOT / ".noise_clips"
    out = []
    for src in wavs(DATA_ROOT / "noise"):
        try:
            with wave.open(str(src)) as w:
                params, rate = w.getparams(), w.getframerate()
                step = rate * NOISE_CLIP_S
                k = 0
                while True:
                    frames = w.readframes(step)
                    if len(frames) < step * params.sampwidth * params.nchannels:
                        break  # a short tail isn't worth a clip
                    dst = out_dir / f"{src.stem}_{k:03d}.wav"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with wave.open(str(dst), "wb") as o:
                        o.setparams(params)
                        o.writeframes(frames)
                    out.append(dst)
                    k += 1
        except (wave.Error, EOFError) as e:
            log(f"room sound {src.name} skipped: {e}")
    return out


def load_data() -> dict:
    pos = wavs(DATA_ROOT / "takes/positive")
    neg = wavs(DATA_ROOT / "takes/negative") + wavs(DATA_ROOT / "false-wakes")
    noise = noise_clips()
    hold = [str(p.relative_to(DATA_ROOT)) for p in pos + neg if held_out(p)]
    counts = {"positives": len(pos) - sum(held_out(p) for p in pos),
              "negatives": len(neg) - sum(held_out(p) for p in neg),
              "room_sound_clips": len(noise), "holdout": hold}
    if ATTACH:  # already uploaded by the runner that started this training
        return counts
    api("POST", "/api/start_session", {"phrase": PHRASE, "language": "en",
                                       "english_accent": "mixed", "tts_mode": "hybrid"})
    for p in pos:
        if not held_out(p):
            upload("/api/upload_personal_sample", {}, p)
    for p in neg + noise:
        if p in neg and held_out(p):
            continue
        r = upload("/api/upload_captured_audio",
                   {"source_device": "ww_runner", "wake_word": PHRASE,
                    "event_type": "false_wake", "notes": p.parent.name}, p)
        # v39 answers {"ok": true, "item": {"saved_as": ...}}; older builds put it at the top or under "sample".
        saved = next((d.get("saved_as") for d in (r, r.get("item") or {}, r.get("sample") or {}) if d.get("saved_as")), None)
        if not saved:
            raise RuntimeError(f"no saved_as for {p.name}: {str(r)[:200]}")
        api("POST", f"/api/captured_audio/{saved}/mark_negative")
    return counts


# Trainer v39 (train_wake_word): personal takes and reviewed negatives only become features inside
# the full augmentation, which the run cache skips ("Augmentation not required"). The cache check
# on 2026-12-19 logged "No personal features found ... continuing without personal weighting", so a
# cached retrain would train without any of Lana's audio. The patch builds just those two feature
# sets in the skip branch, pointing the augmenter's generated-samples input at an empty folder
# (it skips a set with no WAVs). Minutes, not hours.
AUG_SKIP = '    echo "Augmentation not required"\n    echo\n'
PERSONAL_MARK = "# hey-melody ww_runner: personal features"
PERSONAL_PATCH = AUG_SKIP + f"""    {PERSONAL_MARK}
    rm -rf "${{DATA_DIR}}/work/personal_augmented_features" "${{DATA_DIR}}/work/reviewed_negative_features" || :
    mkdir -p "${{DATA_DIR}}/work/.ww_runner_no_generated" || :
    python -u "${{CLIDIR}}/wake_word_sample_augmenter" --data-dir="${{DATA_DIR}}" \\
        --input-dir="${{DATA_DIR}}/work/.ww_runner_no_generated" \\
        --output-dir="${{DATA_DIR}}/work/.ww_runner_no_generated_augmented" || exit 1
    echo "Personal and reviewed-negative features built (ww_runner)"
"""
# What wake_word_sample_trainer logs when the feature sets are (not) there.
NO_PERSONAL = "no personal features found"
NO_NEGATIVES = "no reviewed negative features found"
FOUND_PERSONAL = "found personal features"


def patch_personal_features() -> str:
    """Makes the trainer build personal and reviewed-negative features even when it reuses the cache."""
    if not TRAIN_SCRIPT.is_file():
        return f"skipped: {TRAIN_SCRIPT} not found"
    text = TRAIN_SCRIPT.read_text()
    if PERSONAL_MARK in text:
        return "already patched"
    if text.count(AUG_SKIP) != 1:
        raise RuntimeError(f"{TRAIN_SCRIPT.name} doesn't look like trainer v39 (no single "
                           "'Augmentation not required' branch); not training without Lana's audio")
    TRAIN_SCRIPT.write_text(text.replace(AUG_SKIP, PERSONAL_PATCH))
    return "patched"


def missing_own_audio(lines: list[str], data: dict) -> list[str]:
    """The feature sets the trainer said it's training without, when the runner uploaded audio for them."""
    text = "\n".join(lines).lower()
    out = []
    if data.get("positives") and NO_PERSONAL in text:
        out.append("personal takes")
    if (data.get("negatives") or data.get("room_sound_clips")) and NO_NEGATIVES in text:
        out.append("negatives")
    return out


STEP_RE = re.compile(r"Step (\d+)")


def phase_of(lines: list[str]) -> tuple[str, int | None]:
    step = None
    for line in reversed(lines):
        m = STEP_RE.search(line)
        if m:
            step = int(m.group(1))
            break
    text = "\n".join(lines[-60:])
    if "Training completed" in text or "Training Summary" in text:
        return "finishing", step
    if step is not None:
        return "training", step
    if "Augment" in text:
        return "augmenting", None
    if "Generat" in text or "TTS" in text or "qwen" in text.lower():
        return "generating", None
    if "ownload" in text:
        return "datasets", None
    return "preparing", None


def train(data: dict | None = None) -> dict:
    global UPLOADER
    if not ATTACH:
            api("POST", "/api/train", {"allow_no_personal": False, "train_microwakeword": True,
                                   "train_openwakeword": False, "train_nanowakeword_cnn": False,
                                   "train_nanowakeword_gru": False})
    last_phase, last_report = None, 0.0
    while True:
        if time.monotonic() - STARTED > MAX_HOURS * 3600:
            raise TimeoutError(f"run passed the {MAX_HOURS:g} h cap")
        st = api("GET", "/api/train_status", timeout=30).get("training", {})
        lines = st.get("log_lines") or []
        if not st.get("running") and st.get("exit_code") is not None:
            if st["exit_code"] != 0:
                raise RuntimeError(f"trainer exit code {st['exit_code']}: "
                                   + " | ".join(lines[-3:])[:400])
            return st
        missing = missing_own_audio(lines, data or {})
        if missing:
            raise RuntimeError("the trainer is training without your " + " and ".join(missing)
                               + "; stopped before spending GPU time on it")
        phase, step = phase_of(lines)
        if (UPLOADER is None and DS_KEY_ID and DS_APP_KEY
                and phase in ("generating", "augmenting", "training", "finishing")):
            UPLOADER = MirrorUpload()
            UPLOADER.start()
        if phase != last_phase or time.monotonic() - last_report > 15 * 60:
            report("progress", phase=phase, step=step, total_steps=40000,
                   last_line=(lines[-1] if lines else "")[:200])
            last_phase, last_report = phase, time.monotonic()
        time.sleep(POLL_S)


def models() -> dict:
    cat = api("GET", "/api/trained_wake_words/catalog")
    ww = next((w for w in cat.get("wake_words", []) if w.get("model_file")), None)
    if not ww:
        raise RuntimeError("training finished but the catalog lists no model")
    base = proxy_url(8789) + "/api/trained_wake_words/"
    files = [ww["model_file"], ww.get("json_file") or "", f'{ww["key"]}.esphome.json']
    out = {}
    for f in filter(None, files):
        code, data = request("GET", TRAINER + "/api/trained_wake_words/" + f, timeout=60)
        if code == 200:
            out[f] = {"url": base + f, "sha256": hashlib.sha256(data).hexdigest(),
                      "bytes": len(data)}
    return {"files": out, "calibration_recall": ww.get("calibration_recall"),
            "false_accepts_per_hour": ww.get("calibration_false_accepts_per_hour")}


GATE_PY = r'''
import json, sys, wave
import numpy as np
from pymicro_features import MicroFrontend
from ai_edge_litert.interpreter import Interpreter

def score(model, path):
    it = Interpreter(model_path=model); it.allocate_tensors()
    i = it.get_input_details()[0]; o = it.get_output_details()[0]
    stride = i["shape"][1]; s, z = i["quantization"]; os_, oz = o["quantization"]
    fe = MicroFrontend()
    audio = b"\x00" * 32000 + wave.open(path).readframes(10**7) + b"\x00" * 16000
    feats, probs, idx = [], [], 0
    while idx + 320 <= len(audio):
        r = fe.process_samples(audio[idx:idx + 320]); idx += r.samples_read * 2
        if r.features:
            feats.append(r.features)
            if len(feats) == stride:
                x = np.round(np.array(feats) / s + z).clip(-128, 127).astype(np.int8).reshape(i["shape"])
                it.set_tensor(i["index"], x); it.invoke()
                probs.append((it.get_tensor(o["index"]).astype(np.float32).flatten()[0] - oz) * os_)
                feats = []
    p = np.array(probs)
    w = np.convolve(p, np.ones(5) / 5, "valid") if len(p) >= 5 else p
    return float(w.max()) if len(w) else 0.0

model, files = sys.argv[1], sys.argv[2:]
print(json.dumps({f: round(score(model, f), 4) for f in files}))
'''


def gate_python() -> Path:
    py = GATE_VENV / "bin/python"
    if not py.exists():
        subprocess.run([sys.executable, "-m", "venv", str(GATE_VENV)], check=True)
        subprocess.run([str(py), "-m", "pip", "install", "-q", "pymicro-features",
                        "ai-edge-litert", "numpy"], check=True, timeout=900)
    return py


def current_model() -> Path | None:
    """The shipped model (and its manifest, so eval_models uses its cutoff)."""
    cur = GATE_VENV / "current.tflite"
    code, data = request("GET", CURRENT_MODEL_URL, timeout=60)
    if code != 200:
        return None
    GATE_VENV.mkdir(parents=True, exist_ok=True)
    cur.write_bytes(data)
    code, spec = request("GET", CURRENT_MODEL_URL.rsplit(".", 1)[0] + ".json", timeout=60)
    if code == 200:
        cur.with_suffix(".json").write_bytes(spec)
    return cur


def new_manifest(new: Path, files: dict) -> None:
    """Put the trainer's ESPHome manifest next to the new model, so the scorecard uses the
    cutoff it ships with. Without it eval_models falls back to 0.97 while the shipped json
    says 0.99 (run 20261228-065740 was scored looser than it shipped)."""
    for name in (f for f in files if f.endswith(".json")):
        code, spec = request("GET", TRAINER + "/api/trained_wake_words/" + name, timeout=60)
        try:
            if code == 200 and "probability_cutoff" in json.loads(spec).get("micro", {}):
                new.with_suffix(".json").write_bytes(spec)
                return
        except (ValueError, AttributeError):
            continue
    log("no manifest with a cutoff for the new model; the scorecard uses eval_models' default")


def eval_tools() -> tuple[Path, Path | None]:
    """eval_models.py (next to this file in tests, else from EVAL_URL) and the VAD model."""
    GATE_VENV.mkdir(parents=True, exist_ok=True)
    script = GATE_VENV / "eval_models.py"
    here = Path(__file__).with_name("eval_models.py")
    if here.is_file():
        shutil.copy2(here, script)
    else:
        code, data = request("GET", EVAL_URL, timeout=60)
        if code != 200:
            raise RuntimeError(f"eval_models.py download -> {code}")
        script.write_bytes(data)
    vad = GATE_VENV / "vad.tflite"
    for ext in (".tflite", ".json"):
        if not vad.with_suffix(ext).exists():
            code, data = request("GET", VAD_URL + ext, timeout=60)
            if code == 200:
                vad.with_suffix(ext).write_bytes(data)
    return script, vad if vad.exists() else None


def scorecard(models_: dict[str, Path]) -> dict:
    """Score models on the fixed test set (B2 test/), raw and with the speech filter. Never fatal."""
    test = DATA_ROOT / "test"
    if not any(test.rglob("*.wav")):
        return {"error": "no test set yet (B2 hey-melody/test/ is empty)"}
    try:
        py = gate_python()
        script, vad = eval_tools()
        cmd = [str(py), "-I", str(script), str(test), *map(str, models_.values()), "--json"]
        if vad:
            cmd += ["--vad", str(vad)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, check=True)
        out = json.loads(r.stdout)
        tags = {hashlib.sha256(p.read_bytes()).hexdigest()[:8]: label for label, p in models_.items()}
        for tag, row in out.items():
            row["label"] = tags.get(tag, "")
        return out
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:300]}


def gate(new_model: Path, holdout: list[str]) -> dict:
    """Score held-back takes with the new and the current model (never fatal)."""
    try:
        files = [str(DATA_ROOT / h) for h in holdout]
        if not files:
            return {"error": "no held-back takes"}
        py = gate_python()
        script = GATE_VENV / "gate_score.py"
        script.write_text(GATE_PY)
        models_ = {"new": str(new_model)}
        cur = current_model()
        if cur:
            models_["current"] = str(cur)
        out = {}
        for label, m in models_.items():
            r = subprocess.run([str(py), "-I", str(script), m, *files], capture_output=True,
                               text=True, timeout=1800, check=True)
            scores = json.loads(r.stdout.strip().splitlines()[-1])
            pos = [v for k, v in scores.items() if "/takes/positive/" in k]
            neg = [v for k, v in scores.items() if "/takes/positive/" not in k]
            out[label] = {f"{t}": {"hey_melody_woke": sum(v >= t for v in pos),
                                   "near_miss_woke": sum(v >= t for v in neg)}
                          for t in (0.95, 0.99)}
            out[label]["scores"] = {Path(k).name: v for k, v in scores.items()}
        pos_n = sum("/takes/positive/" in f for f in files)
        out["held_back"] = {"hey_melody": pos_n, "near_miss": len(files) - pos_n}
        return out
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:300]}


# What the trainer logs when it finds each cached piece (trainer v39, read on the pod 2026-12-17).
REUSE_SAMPLES = "reusing the matching"
REUSE_FEATURES = "augmentation not required"
REUSE_VENV = "healthy training venv"
# Signs it is rebuilding instead: generation or augmentation with a progress count.
REBUILD_RE = re.compile(r"(?i)\b(generat\w*|synthesi\w*|augment\w*)\b[^\n]*?\b\d+\s*/\s*\d+")


def check_verdict(lines: list[str], data: dict | None = None) -> dict:
    """Reads the trainer's log: does it reuse the cached voices and features, and still use Lana's audio?"""
    text = "\n".join(lines).lower()
    samples = REUSE_SAMPLES in text
    features = REUSE_FEATURES in text or STEP_RE.search("\n".join(lines)) is not None
    markers = (REUSE_SAMPLES, REUSE_FEATURES, REUSE_VENV)
    # The patch's own augmenting of takes and negatives is expected, not a rebuild.
    rebuilding = [l for l in lines if REBUILD_RE.search(l) and not any(m in l.lower() for m in markers)
                  and "(personal" not in l and "(reviewed negatives" not in l]
    missing = missing_own_audio(lines, data or {})
    # With takes uploaded, a pass also needs the trainer to say it found their features.
    own = not (data or {}).get("positives") or FOUND_PERSONAL in text
    verdict = ("fail" if missing else "pass" if samples and features and own
               else "fail" if rebuilding else "pending")
    return {"verdict": verdict, "samples_reused": samples, "features_reused": features,
            "venv_reused": REUSE_VENV in text, "rebuilding": rebuilding[-3:],
            "missing_own_audio": missing}


def check(data: dict | None = None) -> dict:
    """CHECK=1: start training like a real run, stop watching at the first clear answer."""
    api("POST", "/api/train", {"allow_no_personal": False, "train_microwakeword": True,
                               "train_openwakeword": False, "train_nanowakeword_cnn": False,
                               "train_nanowakeword_gru": False})
    t0, lines, v = time.monotonic(), [], {"verdict": "pending"}
    while time.monotonic() - t0 < CHECK_MIN * 60:
        st = api("GET", "/api/train_status", timeout=30).get("training", {})
        lines = st.get("log_lines") or lines
        v = check_verdict(lines, data)
        if v["verdict"] != "pending":
            break
        if not st.get("running") and st.get("exit_code") is not None:
            v["verdict"] = "fail"
            v["rebuilding"] = [f"trainer stopped (exit {st['exit_code']}) before the answer"]
            break
        report("progress", phase="checking", last_line=(lines[-1] if lines else "")[:200])
        time.sleep(POLL_S)
    if v["verdict"] == "pending":
        v["verdict"] = "unclear"
    v["minutes"] = round((time.monotonic() - t0) / 60, 1)
    v["log_tail"] = [l[:200] for l in lines[-40:]]
    # Can one session train more than once with other settings? (versions per run)
    code, data = request("GET", TRAINER + "/openapi.json", timeout=30)
    try:
        paths = sorted(json.loads(data).get("paths", {})) if code == 200 else []
    except ValueError:
        paths = []
    v["trainer_api"] = [p for p in paths if "train" in p][:40]
    cur = current_model()
    v["scorecard"] = scorecard({"current": cur}) if cur else {"error": "current model download failed"}
    return v


def wait_for_ack(result: dict) -> bool:
    """Report "done" and wait for Home Assistant to confirm it saved the model.

    Resends "done" every DONE_RESEND_MIN while unconfirmed, so HA being down or
    restarting when the run ends only delays the save (HA skips a run it already
    saved and just confirms again). Gives up after ACK_WAIT_MIN."""
    deadline = time.monotonic() + ACK_WAIT_MIN * 60
    sends = 0
    while True:
        report("done", ack_url=proxy_url(ACK_PORT) + "/ack", ack_token=ACK_TOKEN,
               resend=sends, **result)
        sends += 1
        left = deadline - time.monotonic()
        step = min(left, DONE_RESEND_MIN * 60) if DONE_RESEND_MIN > 0 else left
        if ACKED.wait(max(step, 0)):
            return True
        if time.monotonic() >= deadline:
            return False
        log(f"no confirmation yet, resending done ({sends})")


def save_cache() -> str:
    report("progress", phase="finishing", last_line="Saving samples and trainer setup to B2 for next time")
    try:
        r = cache_push()
    except Exception as e:  # noqa: BLE001  never fatal: the model matters more
        r = f"failed: {e}"[:300]
    log(f"run cache: {r}")
    return r


def main() -> None:
    start_ack_server()
    report("booted", trainer_url=proxy_url(8789), dry_run=DRY_RUN)
    try:
        if not ATTACH:
            check_keys()
        wait_for_trainer()
        if ATTACH:
            data = load_data()
            cached = None
            report("progress", phase="attached", last_line="Following the training that's already running")
        else:
            if B2_KEY_ID and B2_APP_KEY:
                b2_retry("training data", b2_download)
            else:
                wait_for_data()
            cached = b2_retry("saved voices", cache_pull)
            log(f"run cache: {cached}")
            if EXPECT_CACHE and not voices_ready():
                raise SetupFailed(f"this run was meant to reuse the saved voices, but they aren't there (cache: {cached}), "
                                  "so I stopped before training")
            restored = restore_cache()
            data = load_data()
            try:
                log(f"dataset mirror: pulled {mirror_pull()} files")
            except Exception as e:  # noqa: BLE001  fall back to the trainer's own downloads
                log(f"dataset mirror pull failed: {e}")
            if PREFETCH:
                report("progress", phase="datasets", last_line="Fetching CHiME-Home (resumable, with retries)")
                log(f"CHiME-Home: {prefetch_chime()}")
            data["own_audio_patch"] = patch_personal_features()
            log(f"own audio patch: {data['own_audio_patch']}")
            report("training_started", restored_cached_clips=restored, run_cache=cached,
                   voices_ready=voices_ready(), check=CHECK, **data)
        if CHECK:
            result = check(data)
            result["run_cache"] = cached
            report("checked", **result)
            finish(True, f"cache check finished: {result['verdict']}")
            return
        train(data)
        result = models()
        model_file = next((f for f in result["files"] if f.endswith(".tflite")), None)
        if model_file and GATE:
            new = GATE_VENV.parent / f"new_{RUN_ID}.tflite"
            code, blob = request("GET", TRAINER + "/api/trained_wake_words/" + model_file, timeout=60)
            if code == 200:
                new.write_bytes(blob)
                new_manifest(new, result["files"])
                report("gating", held_back=len(data["holdout"]))
                result["gate"] = gate(new, data["holdout"])
                cur = current_model()
                result["scorecard"] = scorecard({"new": new, **({"current": cur} if cur else {})})
    except Exception as e:  # noqa: BLE001
        if CHECK:  # nothing on this pod is worth keeping
            report("failed", message=f"cache check: {e}"[:500], check=True)
            finish(True, "cache check failed")
            return
        if isinstance(e, SetupFailed):  # before training: nothing to save, so don't pay for the disk
            report("failed", message=str(e)[:500])
            finish(True, "stopped before training")
            return
        mirror_wait()
        save_cache()
        report("failed", message=str(e)[:500])
        finish(False, "failed")
        return
    mirror = mirror_wait()
    if mirror:
        result["dataset_mirror"] = mirror
    result["run_cache"] = save_cache()
    cache_failed = result["run_cache"].startswith("failed")
    if wait_for_ack(result):
        if cache_failed:
            # The model is safe, but the samples only live on this disk: stop, don't delete.
            finish(False, "model saved by Home Assistant, but the B2 run cache upload failed; "
                          "disk kept so the samples can be saved by hand")
        finish(True, "model saved by Home Assistant")
    else:
        finish(False, f"no confirmation from Home Assistant within {ACK_WAIT_MIN:g} min")


if __name__ == "__main__":
    main()
