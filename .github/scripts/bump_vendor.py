#!/usr/bin/env python3
"""Move each device's vendor package to the vendor's latest release tag,
and .github/esphome-version to the latest ESPHome release.

A device file pins its vendor like this (tag after the @):
    vendor: github://esphome/home-assistant-voice-pe/home-assistant-voice.factory.yaml@26.9.0
Any raw.githubusercontent.com/<same repo>/<tag>/ URLs in the file (pinned
sound files) move with it. Prints the files it changed, one per line.
Pre-releases and drafts are ignored.
"""
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

PIN = re.compile(r"github://([\w.-]+/[\w.-]+)/\S+?@([\w.\-]+)")


def latest_tag(repo: str) -> str | None:
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/releases/latest",
        headers={"Accept": "application/vnd.github+json",
                 "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["tag_name"]
    except Exception as e:  # no releases, rate limit, ...
        print(f"warning: {repo}: {e}", file=sys.stderr)
        return None


changed = []
for path in sorted(Path("devices").glob("*.yaml")):
    text = path.read_text()
    new = text
    for repo, tag in set(PIN.findall(text)):
        latest = latest_tag(repo)
        if not latest or latest == tag:
            continue
        new = new.replace(f"@{tag}", f"@{latest}")
        new = new.replace(f"raw.githubusercontent.com/{repo}/{tag}/",
                          f"raw.githubusercontent.com/{repo}/{latest}/")
        print(f"{path}: {repo} {tag} -> {latest}", file=sys.stderr)
    if new != text:
        path.write_text(new)
        changed.append(str(path))

# ESPHome itself: devices without a vendor package (the Bluetooth proxies) are
# rebuilt when a new ESPHome release comes out.
ver_file = Path(".github/esphome-version")
try:
    with urllib.request.urlopen("https://pypi.org/pypi/esphome/json", timeout=30) as r:
        latest_esphome = json.load(r)["info"]["version"]
except Exception as e:
    print(f"warning: pypi: {e}", file=sys.stderr)
    latest_esphome = None
if latest_esphome and ver_file.read_text().strip() != latest_esphome:
    print(f"esphome {ver_file.read_text().strip()} -> {latest_esphome}", file=sys.stderr)
    ver_file.write_text(latest_esphome + "\n")
    changed.append(str(ver_file))
print("\n".join(changed))
