#!/usr/bin/env python3
"""Move each device's vendor package to the vendor's latest release tag,
and .github/esphome-version to the latest ESPHome release.

A device file pins its vendor like this (tag after the @):
    vendor: github://esphome/home-assistant-voice-pe/home-assistant-voice.factory.yaml@26.9.0
Any raw.githubusercontent.com/<same repo>/<tag>/ URLs in the file (pinned
sound files) move with it. Prints the files it changed, one per line.
An "ext_comp_repo_ref: <tag>" line (Satellite1's components) moves too, and a
device with an "# esphome-version:" line gets the version from the vendor's
requirements.txt at that tag. Pre-releases and drafts are ignored.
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


def vendor_esphome(repo: str, tag: str) -> str | None:
    """The ESPHome version the vendor builds this release with."""
    try:
        with urllib.request.urlopen(
                f"https://raw.githubusercontent.com/{repo}/{tag}/requirements.txt", timeout=30) as r:
            found = re.search(r"^esphome==([\w.]+)", r.read().decode(), re.M)
            return found.group(1) if found else None
    except Exception as e:
        print(f"warning: {repo} requirements.txt: {e}", file=sys.stderr)
        return None


ESPHOME_LINE = re.compile(r"^# esphome-version: *\S+", re.M)

changed = []
for path in sorted(Path("devices").glob("*.yaml")):
    text = path.read_text()
    new = text
    for repo, tag in set(PIN.findall(text)):
        latest = latest_tag(repo)
        if not latest or latest == tag:
            continue
        if ESPHOME_LINE.search(new):
            esphome = vendor_esphome(repo, latest)
            if not esphome:
                continue  # stay on the old release, try again tomorrow
            new = ESPHOME_LINE.sub(f"# esphome-version: {esphome}", new)
            new = new.replace(f"ext_comp_repo_ref: {tag}", f"ext_comp_repo_ref: {latest}")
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
