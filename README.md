# esphome-firmware

Firmware feed for Lana's voice devices (Voice PE now, Satellite1 later):
vendor firmware plus our own changes, built by GitHub Actions and published
on GitHub Pages, so each device's own update entity in Home Assistant offers
it with one tap, like the stock firmware.

- `devices/<name>.yaml`: thin config. Pulls the vendor's config as a remote
  package pinned to a release tag, then adds our changes. No secrets: Wi-Fi
  comes from Improv and Home Assistant sets the API key.
- Daily, `.github/scripts/bump_vendor.py` moves the tag to the vendor's
  latest release; a change rebuilds and publishes.
- Feed: `https://replicaobscura.github.io/esphome-firmware/<name>/manifest.json`
- Version: `<vendor tag>-<hash of the device file>`.
- Rollback: turn on the device's hidden "Stock firmware updates" switch;
  the update entity then offers the stock vendor firmware.

Bluetooth proxies are NOT here: their firmware has Wi-Fi credentials baked
in, so they stay in the ESPHome Builder (home-assistant-config, esphome/).
