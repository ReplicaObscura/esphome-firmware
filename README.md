# esphome-firmware

Firmware feed for Lana's voice devices (Voice PE and Satellite1):
vendor firmware plus our own changes, built by GitHub Actions and published
on GitHub Pages, so each device's own update entity in Home Assistant offers
it with one tap, like the stock firmware.

- `devices/<name>.yaml`: thin config. Pulls the vendor's config as a remote
  package pinned to a release tag, then adds our changes. No secrets: Wi-Fi
  comes from Improv and Home Assistant sets the API key.
- Daily, `.github/scripts/bump_vendor.py` moves the tag to the vendor's
  latest release; a change rebuilds and publishes. It also retries when the last
  build never got published (the feed's `source.txt` says which commit it holds).
- A device that fails to build keeps the firmware it already had on the feed; the
  others publish as usual. Home Assistant alerts Lana when a run fails.
- A pull request builds every device and publishes nothing.
- `devices/satellite1.yaml` pins its own ESPHome version (`# esphome-version:`),
  because the maker's release only builds with the one it was made for. It moves
  together with the maker's release.
- `devices/wake_words/hey_melody.json`: `version` is ESPHome's manifest format and
  stays 2. The model's own number is on the `# wake-word-model:` line in
  `devices/voice-pe.yaml`, written by Home Assistant when a model ships.
- Feed: `https://replicaobscura.github.io/esphome-firmware/<name>/manifest.json`
- Version: `<vendor tag>-<hash of the device file>` (Satellite1: and the wake word files).
- `devices/speakers/ring_countdown.yaml`: a countdown on the light ring that Home Assistant can
  start (action `ring_countdown`). On the Voice PE and the Satellite1.
- Rollback: turn on the device's hidden "Stock firmware updates" switch;
  the update entity then offers the stock vendor firmware.

The 9 Bluetooth proxies are here too (`devices/common/bt-proxy.yaml` is their
shared, secret-free base; Wi-Fi and the API key stay on each device).
