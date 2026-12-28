# Wake word training on RunPod

`ww_runner.py` runs an unattended microWakeWord training run on a RunPod pod and
reports to Home Assistant (`packages/wake_word_training.yaml` in the config repo),
which saves the finished model and lets the pod terminate itself.

No laptop browser has to stay open, and the pod never bills after it's done.

## Data layout (Backblaze B2, bucket `wakeword-cache`)

```
hey-melody/
  *.wav                 cached synthetic "Hey Melody" clips (50,000 from Dec 2026)
  takes/positive/*.wav  real "Hey Melody" takes, any speaker (lana_..., raven_...)
  takes/negative/*.wav  near-miss takes ("Melody", "Hey Mel", ...)
  false-wakes/*.wav     clips the phone app marked "Not for you" (uploaded by the app)
  noise/*.wav           room sound (minutes long: quiet room, music, TV, handling the phone);
                        the runner cuts it into 3 s negatives
  test/{positive,near-miss,false-wakes,noise}/   the fixed test set: never trained on,
                        scored by eval_models.py for the scorecard
```

The runner holds back one in four real takes (by file name hash) for testing the
new model against the current one. `HOLDOUT_EVERY` changes that.

## Scoring models on a fixed test set (`eval_models.py`)

Run 4's model passed the gate and still woke on drums and phone handling, because the gate only
had spoken takes. `eval_models.py` scores any number of models on a test folder with
`positive/`, `near-miss/`, `false-wakes/` and `noise/` (long recordings, scored as false wakes
per hour), each on its own and with the phone's speech filter (microWakeWord's VAD model,
`--vad`). Its detection rules copy the app's `WakeDetector` and `SpeechGate`, and
`test_eval_models.py` checks them against the same cases as the app's tests.

```
pip install pymicro-features ai-edge-litert numpy
python -I eval_models.py TEST_DIR f30ca857.tflite e8211e47.tflite --vad vad.tflite
```

Put each model's micro manifest next to it with the same name (`e8211e47.json`) so its own
cutoff is used. The test folder must never be used for training. The plan is a
`hey-melody/test/` prefix in B2 that the runner never downloads into training, scored by the
gate before a model is offered to ship.

## Cache check (`CHECK=1`)

Before paying for a real run, `CHECK=1` proves the B2 run cache works. The runner restores
everything exactly as a real run does, starts training, and watches the trainer's log only until
it says whether it reuses the cached voices ("Reusing the matching ...") and features
("Augmentation not required", or training steps starting). It then lists the trainer's API (can
one session train more than once?), scores the shipped model on `test/`, reports `checked` with
`verdict` pass / fail / unclear plus the log tail, and terminates the pod. It never uploads the
run cache, so a check can't overwrite it. `CHECK_MIN` (45) caps the wait for an answer. HA starts
it on the cheapest available GPU (the trainer needs an NVIDIA GPU, and CPU pods can't take the
template's volume disk).

## Your own audio in a cached run (trainer v39)

Trainer v39 turns personal takes (`/data/personal_samples`) and reviewed negatives (false wakes,
near misses, room sound) into features only inside its full augmentation step, which the run cache
skips ("Augmentation not required"). The 2026-12-19 cache check logged "No personal features
found ... continuing without personal weighting", so a cached retrain would have trained on none of
Lana's audio. Before training, the runner patches the trainer's `train_wake_word` (`TRAIN_SCRIPT`)
so the skip branch builds just those two feature sets (the augmenter's generated-samples input points
at an empty folder). If the script doesn't match v39, the runner refuses to train. While training, or
in a cache check, a "No personal features found" / "No reviewed negative features found" line for
audio the runner uploaded fails the run at once (`missing_own_audio`), and a check only passes once the
trainer says "Found personal features".

## Scorecard

After a real run the done report carries `scorecard`: `eval_models.py` on `test/` for the new
model and the shipped one (with its manifest's cutoff), raw and with the speech filter. The old
held-back `gate` stays next to it until the test set is big enough.

## RunPod template (`hey-melody-wakeword-trainer`)

- Image `ghcr.io/tatertotterson/microwakeword:v39`, RTX 4090, volume disk 300 GB at `/data`.
- HTTP ports: `8789` (trainer UI) and `8790` (runner confirmation endpoint).
- Environment:
  - `TAR_OPTIONS=--no-same-owner` (RunPod blocks tar's chown)

Before training, the runner fetches CHiME-Home itself (resuming and retrying, checked with `gzip -t`) into
`/data/training_datasets/downloads/chime_home.tar.gz`. The trainer's own `setup_chime` then finds it and skips its
single-shot curl from archive.org, which failed runs 2 and 3. `PREFETCH=0` turns this off.

**Noise-set mirror in B2.** With `B2_DS_KEY_ID` / `B2_DS_APP_KEY` set (a B2 key limited to bucket `wakeword-cache`,
prefix `datasets/`, read and write; template env `{{ RUNPOD_SECRET_b2_ds_key_id }}` / `{{ RUNPOD_SECRET_b2_ds_app_key }}`),
the runner pulls `datasets/` into `/data/training_datasets` before training, so the trainer's setup scripts find the
converted `*_16k` folders and their `downloads/*_filecount` files and skip AudioSet/FMA/CHiME entirely. Once the trainer
is past its dataset step, it uploads whatever the mirror is missing in the background and waits for that (up to
`DS_UPLOAD_WAIT_MIN`, 90) before reporting done; the result is in the done report as `dataset_mirror`. Raw archives and
unconverted folders are never mirrored. Without the key, nothing changes.

**Run cache in B2** (same key, `datasets/_cache/`). A fresh pod used to rebuild three things for hours: the trainer's
venvs (`/data/.venv` ~19 GB, `/data/.recorder-venv` ~11 GB; 40-80 min), the 50k synthetic samples (5-18 h) and their
augmented features (1.5-4 h). After a run (done or failed) the runner saves `work/wake_word_samples/` (only with its
`.generation_manifest.json`), `work/wake_word_samples_augmented/` (only with `.augmentation_version`) and a tar of each
venv (once per image), in `CACHE_CHUNK_MB` (256) pieces, and deletes stale sample objects. Before training it restores
them and makes the features newer than `0.wav`, which is what the trainer checks to skip augmentation. The trainer only
reuses samples when the manifest signature and wav count match, so a phrase or voice-setting change regenerates.
Your own takes never go in the cache. `CACHE=0` turns it off.

**No cache, no run** (Lana 2026-12-22). Right after boot the runner tests both B2 keys and reports them as `b2_keys`
(`ok`, `refused`, `unknown` for an outage, `none`); Home Assistant raises or clears a repair per key. A refused key, or
training data or a cache that still can't be restored after four tries (about 14 minutes), ends the run before training
and terminates the pod, so a failed restore never turns into the 30-hour version. With `EXPECT_CACHE=1` (Home Assistant
sets it when the price it showed counted on the cache) an empty or incomplete cache stops the run too. To train without
the cache on purpose, set `CACHE=0`.

**ATTACH=1** (with the old `RUN_ID`) follows a training that is already running on the pod, e.g. after the first
runner died: no setup, no new `/api/train`, then the usual model save, cache save and done report.
  - `REC_PORT=8789`
  - `HA_WEBHOOK_URL={{ RUNPOD_SECRET_ha_wakeword_webhook }}` (a RunPod secret holding
    `https://<Nabu Casa URL>/api/webhook/<wake_word_training_webhook_id>`)
  - `B2_KEY_ID={{ RUNPOD_SECRET_b2_wakeword_key_id }}` and
    `B2_APP_KEY={{ RUNPOD_SECRET_b2_wakeword_app_key }}`: a B2 application key limited to
    bucket `wakeword-cache`, read-only (listFiles + readFiles). With these the runner
    downloads the data itself; without them it waits for a manual Cloud Sync copy.
- Container start command (keeps the image's own start script):

  ```
  bash -lc 'curl -fsSL https://raw.githubusercontent.com/ReplicaObscura/esphome-firmware/main/training/ww_runner.py -o /root/ww_runner.py && (nohup python3 /root/ww_runner.py > /data/ww_runner.log 2>&1 &); exec /root/mww-scripts/run.sh'
  ```

RunPod sets `RUNPOD_POD_ID` and a pod-scoped `RUNPOD_API_KEY` in every pod. The runner
uses them to stop or terminate its own pod.

## A run

1. Deploy the template (add the 300 GB volume disk on the deploy page if it shows "no volume").
2. HA pushes "Wake word pod is up". With the B2 secrets the runner downloads the data
   itself (about 50,000 files, a few minutes). Without them HA pushes "needs its data":
   Pod > Cloud Sync > Copy from Backblaze B2: `wakeword-cache/hey-melody` into `/data/b2/hey-melody`.
3. (gone: the B2 download replaces the manual copy)
4. Training starts on its own once the data is there. Progress shows in `sensor.wake_word_training`.
5. On "done", HA saves the files to `/config/wake_word/runs/<run_id>/`, queues a commit,
   confirms to the pod, and the pod terminates. Until it's confirmed the pod resends
   "done" every 10 minutes (`DONE_RESEND_MIN`), so HA being down or restarting when the
   run ends only delays the save; HA skips a run it already saved and just confirms
   again. Without a confirmation within 2 hours the pod stops instead (keeps its disk; terminate it by hand after saving the files).
   It also only stops when the B2 run-cache upload failed (`run_cache` starts with
   "failed"), so the generated samples survive for a retry.
6. The runner scores the held-back takes with the new model and the current one
   (`devices/wake_words/hey_melody.tflite` on main) and sends the counts with "done":
   how many "Hey Melody" takes and near-misses wake each model at 0.95 and 0.99.
   Ship it only if the new model wakes on as many "Hey Melody" takes and fewer near-misses.

Failures (bad data, trainer exit code, the 8-hour cap) push to Maintenance and stop the pod. Failures before training
terminate it instead, because nothing on the disk is worth keeping.

## Not verified yet (first run on a cheap CPU pod)

- Whether trainer v39 skips voice generation when `/data/work/wake_word_samples` is
  already full (the runner restores the B2 cache there before training).
- Whether the pod-scoped `RUNPOD_API_KEY` may stop or terminate its own pod, and which
  API (`api.runpod.io/v2` or `rest.runpod.io/v1`) answers. Run once with `DRY_RUN=1`
  unset and watch the RunPod console.

## Tests

```
python3 -m unittest training/test_ww_runner.py
```

Runs the whole flow against a fake trainer and a fake Home Assistant (dry run).
