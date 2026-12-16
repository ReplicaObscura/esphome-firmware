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
```

The runner holds back one in four real takes (by file name hash) for testing the
new model against the current one. `HOLDOUT_EVERY` changes that.

## RunPod template (`hey-melody-wakeword-trainer`)

- Image `ghcr.io/tatertotterson/microwakeword:v39`, RTX 4090, volume disk 300 GB at `/data`.
- HTTP ports: `8789` (trainer UI) and `8790` (runner confirmation endpoint).
- Environment:
  - `TAR_OPTIONS=--no-same-owner` (RunPod blocks tar's chown)
  - `REC_PORT=8789`
  - `HA_WEBHOOK_URL={{ RUNPOD_SECRET_ha_wakeword_webhook }}` (a RunPod secret holding
    `https://<Nabu Casa URL>/api/webhook/<wake_word_training_webhook_id>`)
- Container start command (keeps the image's own start script):

  ```
  bash -lc 'curl -fsSL https://raw.githubusercontent.com/ReplicaObscura/esphome-firmware/main/training/ww_runner.py -o /root/ww_runner.py && (nohup python3 /root/ww_runner.py > /data/ww_runner.log 2>&1 &); exec /root/mww-scripts/run.sh'
  ```

RunPod sets `RUNPOD_POD_ID` and a pod-scoped `RUNPOD_API_KEY` in every pod. The runner
uses them to stop or terminate its own pod.

## A run

1. Deploy the template (add the 300 GB volume disk on the deploy page if it shows "no volume").
2. HA pushes "Wake word pod is up", then "needs its data".
3. Pod > Cloud Sync > Copy from Backblaze B2: `wakeword-cache/hey-melody` into `/data/b2/hey-melody`.
4. Training starts on its own once the copy settles. Progress shows in `sensor.wake_word_training`.
5. On "done", HA saves the files to `/config/wake_word/runs/<run_id>/`, queues a commit,
   confirms to the pod, and the pod terminates. Without a confirmation within 2 hours
   the pod stops instead (keeps its disk; terminate it by hand after saving the files).
6. Gate the model on the held-back takes, then ship it (`devices/wake_words/`, phone app).

Failures (bad data, trainer exit code, the 8-hour cap) push to Maintenance and stop the pod.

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
