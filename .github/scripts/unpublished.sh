#!/usr/bin/env bash
# Prints why the published feed is behind this commit, or nothing when it's up to date.
# The feed's source.txt holds the commit it was built from. Used by the daily run, so a
# build that failed (or a publish that failed) is tried again instead of being forgotten.
set -euo pipefail
feed="${FEED:-https://replicaobscura.github.io/esphome-firmware}"
body=$(mktemp)
code=$(curl -sSL --retry 3 --max-time 30 -o "$body" -w '%{http_code}' "$feed/source.txt") || code=000
case "$code" in
  200) sha=$(tr -d '[:space:]' < "$body") ;;
  404) echo "the feed has no source.txt"; exit 0 ;;
  *) echo "warning: couldn't read the feed (HTTP $code), not rebuilding" >&2; exit 0 ;;
esac
if ! git cat-file -e "$sha^{commit}" 2>/dev/null; then
  echo "the feed's commit isn't in this repo"
elif ! git diff --quiet "$sha" HEAD -- devices .github/esphome-version; then
  echo "device files changed since the feed was built"
fi
