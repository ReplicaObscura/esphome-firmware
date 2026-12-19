"""Score Hey Melody models on a fixed test set, the way the phone app listens.

    python eval_models.py TEST_DIR MODEL.tflite [MODEL.tflite ...] [--vad vad.tflite] [--json]

TEST_DIR holds 16 kHz mono 16-bit WAVs in these folders (any can be missing):

    positive/     "Hey Melody" said for real. Each clip should wake her.
    near-miss/    "Melody", "Hey Mel", ... Each clip should not.
    false-wakes/  clips that woke a model by mistake (from the phone). Each should not.
    noise/        long recordings with no "Hey Melody" in them: music, drums, TV, the phone
                  being handled. Scored as false wakes per hour.

Nothing in TEST_DIR may ever be used for training, or the numbers mean nothing.

Each model is scored twice: on its own, and with the speech filter ("Only wake on speech":
microWakeWord's VAD model must have heard speech in the second before the wake), unless
--vad is left out. The detection rules copy the app's (core/wake/WakeDetector.kt and
SpeechGate.kt in melody-app): window average of 5 outputs over the model's cutoff, 1.5 s
ignored after the mic opens and after each wake.

Needs: pip install pymicro-features ai-edge-litert numpy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import wave
from pathlib import Path

RATE = 16000
SETTLE_FRAMES = 150          # 1.5 s ignored after a start or a wake (WakeModel.SETTLE_FRAMES)
LOOKBACK_MS = 1000           # SpeechGate look-back
CLIP_PAD_BEFORE_S = 2.0      # short clips get quiet audio first, so the frontend and settle are done
CLIP_PAD_AFTER_S = 1.0
KINDS = ("positive", "near-miss", "false-wakes", "noise")


# ---- detection rules (pure, unit-tested) ---------------------------------------------------

def wake_times(probs: list[int], stride: int, cutoff: float, window: int = 5,
               settle_frames: int = SETTLE_FRAMES) -> list[int]:
    """Frame index (10 ms) of each wake, as WakeDetector.push decides them."""
    settle = (settle_frames + stride - 1) // stride
    threshold = int(cutoff * 255) * window
    recent = [0] * window
    nxt, ignore, out = 0, settle, []
    for k, p in enumerate(probs):
        if ignore > 0:
            ignore -= 1
            continue
        recent[nxt] = p
        nxt = (nxt + 1) % window
        if sum(recent) > threshold:
            out.append((k + 1) * stride)
            recent = [0] * window
            ignore = settle
    return out


def speech_frames(probs: list[int], stride: int, cutoff: float = 0.5, window: int = 5) -> list[int]:
    """Frame index (10 ms) of each VAD inference where SpeechGate's window rule passed."""
    threshold = int(cutoff * 255) * window
    recent = [0] * window
    nxt, out = 0, []
    for k, p in enumerate(probs):
        recent[nxt] = p
        nxt = (nxt + 1) % window
        if sum(recent) > threshold:
            out.append((k + 1) * stride)
    return out


def heard_speech(speech: list[int], frame: int, lookback_ms: int = LOOKBACK_MS) -> bool:
    """SpeechGate.speech at [frame]: the rule passed at most [lookback_ms] before it."""
    lo = frame - lookback_ms // 10
    return any(lo <= s <= frame for s in speech)


# ---- audio and models ----------------------------------------------------------------------

def read_wav(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path.name}: needs 16 kHz mono 16-bit")
        return w.readframes(w.getnframes())


def quiet(seconds: float) -> bytes:
    import numpy as np
    rng = np.random.default_rng(0)  # a little hiss, like a real mic, so the frontend settles
    return rng.normal(0, 30, int(RATE * seconds)).astype("<i2").tobytes()


def features(pcm: bytes):
    import numpy as np
    from pymicro_features import MicroFrontend
    fe, out, i = MicroFrontend(), [], 0
    while i + 320 <= len(pcm):
        r = fe.process_samples(pcm[i:i + 320])
        i += r.samples_read * 2
        if r.features:
            out.append(r.features)
    return np.array(out, dtype=np.float32)


class Model:
    def __init__(self, path: Path):
        from ai_edge_litert.interpreter import Interpreter
        self.path = path
        self.tag = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
        spec = path.with_suffix(".json")
        micro = {}
        if spec.exists():
            j = json.loads(spec.read_text())
            micro = j.get("micro", j)
        self.cutoff = float(micro.get("probability_cutoff", 0.97))
        self.window = int(micro.get("sliding_window_size", 5))
        self.it = Interpreter(model_path=str(path))
        self.it.allocate_tensors()
        d = self.it.get_input_details()[0]
        self.inp, self.stride = d["index"], int(d["shape"][1])
        self.scale, self.zp = d["quantization"]
        self.out = self.it.get_output_details()[0]["index"]

    def run(self, feats) -> list[int]:
        import numpy as np
        # Fresh state per recording: streaming models keep state between calls.
        self.it.reset_all_variables()
        probs = []
        for k in range(len(feats) // self.stride):
            x = feats[k * self.stride:(k + 1) * self.stride]
            q = np.clip(np.round(x / self.scale) + self.zp, -128, 127).astype(np.int8)[None]
            self.it.set_tensor(self.inp, q)
            self.it.invoke()
            probs.append(int(self.it.get_tensor(self.out).flatten()[0]))
        return probs


def evaluate(test_dir: Path, model_paths: list[Path], vad_path: Path | None) -> dict:
    models = [Model(p) for p in model_paths]
    vad = Model(vad_path) if vad_path else None
    if vad and not vad_path.with_suffix(".json").exists():
        vad.cutoff = 0.5  # microWakeWord's own vad.json says 0.5
    res = {m.tag: {"model": m.path.name, "cutoff": m.cutoff} for m in models}
    for kind in KINDS:
        files = sorted((test_dir / kind).glob("*.wav")) if (test_dir / kind).is_dir() else []
        if not files:
            continue
        seconds = 0.0
        tally = {m.tag: {"raw": 0, "filtered": 0, "woke": []} for m in models}
        for f in files:
            pcm = read_wav(f)
            seconds += len(pcm) / 2 / RATE
            if kind != "noise":
                pcm = quiet(CLIP_PAD_BEFORE_S) + pcm + quiet(CLIP_PAD_AFTER_S)
            else:
                pcm = quiet(CLIP_PAD_BEFORE_S) + pcm
            ft = features(pcm)
            speech = speech_frames(vad.run(ft), vad.stride, vad.cutoff, vad.window) if vad else None
            for m in models:
                times = wake_times(m.run(ft), m.stride, m.cutoff, m.window)
                kept = [t for t in times if speech is None or heard_speech(speech, t)]
                t = tally[m.tag]
                if kind == "noise":
                    t["raw"] += len(times)
                    t["filtered"] += len(kept)
                else:
                    t["raw"] += bool(times)
                    t["filtered"] += bool(kept)
                    if times:
                        t["woke"].append(f.name)
        for m in models:
            t = tally[m.tag]
            if kind == "noise":
                hours = seconds / 3600
                res[m.tag][kind] = {"hours": round(hours, 2), "wakes": t["raw"], "wakes_filtered": t["filtered"],
                                    "per_hour": round(t["raw"] / hours, 2) if hours else None,
                                    "per_hour_filtered": round(t["filtered"] / hours, 2) if hours else None}
            else:
                res[m.tag][kind] = {"clips": len(files), "woke": t["raw"], "woke_filtered": t["filtered"],
                                    "woke_on": t["woke"]}
    return res


def table(res: dict, filtered: bool) -> str:
    lines = []
    for tag, r in res.items():
        parts = [f"{tag} (cutoff {r['cutoff']})"]
        for kind in KINDS:
            if kind not in r:
                continue
            k = r[kind]
            if kind == "noise":
                parts.append(f"noise {k['per_hour']}/h" + (f" ({k['per_hour_filtered']}/h filtered)" if filtered else ""))
            else:
                want = "caught" if kind == "positive" else "woke"
                parts.append(f"{kind} {want} {k['woke']}/{k['clips']}" + (f" ({k['woke_filtered']} filtered)" if filtered else ""))
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("test_dir", type=Path)
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--vad", type=Path, help="microWakeWord vad.tflite (with vad.json beside it)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = evaluate(a.test_dir, a.models, a.vad)
    print(json.dumps(res, indent=1) if a.json else table(res, a.vad is not None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
