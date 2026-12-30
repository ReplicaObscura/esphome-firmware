#!/usr/bin/env python3
"""Fill in the devices that didn't build with what the feed already has.

GitHub Pages replaces the whole site at once, so a device that is missing from
the new site would lose its firmware. This copies its published files over, so
one failed device doesn't hold up the others.

Usage: keep_published.py <site folder> <feed url>
Prints the devices that didn't build, one per line.
"""
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def keep(stem: str, site: Path, feed: str) -> None:
    base = f"{feed}/{stem}/"
    try:
        manifest = get(base + "manifest.json")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        print(f"{stem}: nothing published yet", file=sys.stderr)
        return
    paths = set()
    for build in json.loads(manifest)["builds"]:
        paths |= {part["path"] for part in build.get("parts", [])}
        if "ota" in build:
            paths.add(build["ota"]["path"])
    # everything first, so a failed download leaves no half a device behind
    files = {path: get(urllib.parse.urljoin(base, path)) for path in paths}
    files["manifest.json"] = manifest
    root = (site / stem).resolve()
    for path, data in files.items():
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"{stem}: path outside its folder: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print(f"{stem}: kept the published firmware", file=sys.stderr)


def main() -> None:
    site, feed = Path(sys.argv[1]), sys.argv[2].rstrip("/")
    for device in sorted(Path("devices").glob("*.yaml")):
        if not (site / device.stem / "manifest.json").exists():
            print(device.stem)
            keep(device.stem, site, feed)


if __name__ == "__main__":
    main()
