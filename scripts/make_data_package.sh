#!/bin/bash
# Build the raw-data release asset: every per-run JSON and gate summary of the study in one
# archive, plus its SHA-256. The archive is uploaded with a release; it is not committed.
#
#   bash scripts/make_data_package.sh [VERSION]        (VERSION default: v1)
#   -> results-data-<VERSION>.tar.gz and results-data-<VERSION>.tar.gz.sha256 in the repo root
#
# Contents, with paths as in the repo, so unpacking at the repo root puts the files in place:
#   results/runs/<cluster>/<run>.json    one JSON per run (config, validation curve, test accuracy)
#   results/gates/<cluster>/<run>.npz    the gate summary of each run (also committed)
# File modification times are kept: scripts/dev15_cutoff.py reads them.
#
# To use the archive (e.g. for analysis/exploratory/diagnostics.py or scripts/collect.py):
#   shasum -a 256 -c results-data-v1.tar.gz.sha256 && tar -xzf results-data-v1.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION=${1:-v1}
OUT=results-data-$VERSION.tar.gz

# only the per-cluster folders: nothing else under results/runs or results/gates belongs here
stray=$(find results/runs results/gates -mindepth 1 -maxdepth 1 -type f)
if [ -n "$stray" ]; then
    echo "files outside the per-cluster folders (move or delete them first):" >&2
    echo "$stray" >&2
    exit 1
fi

# a sorted file list, so the archive order does not depend on the file system.
# COPYFILE_DISABLE: no macOS "._" resource-fork entries in the archive.
find results/runs results/gates -type f \( -name '*.json' -o -name '*.npz' \) | LC_ALL=C sort \
    | COPYFILE_DISABLE=1 tar -czf "$OUT" -T -
shasum -a 256 "$OUT" > "$OUT.sha256"

echo "$(tar -tzf "$OUT" | grep -c '^results/runs/') run JSONs," \
     "$(tar -tzf "$OUT" | grep -c '^results/gates/') gate files"
echo "$(du -h "$OUT" | cut -f1)  $OUT"
cat "$OUT.sha256"
