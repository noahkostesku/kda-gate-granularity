#!/bin/bash
# Pull per-run JSONs and gate summaries from each cluster's $SCRATCH/kda to one place (laptop or
# any machine with ssh access), one subdir per cluster (DEV-10):
#
#   CLUSTERS="fir nibi" scripts/sync_results.sh [DEST]        (DEST default results)
#   -> DEST/runs/<cluster>/*.json, DEST/gates/<cluster>/*.npz, DEST/ablation/<cluster>.csv (if any)
#   then: python scripts/collect.py --runs results/runs/fir results/runs/nibi
#
# Host per cluster: HOST_<cluster> (e.g. HOST_fir=fir, an ~/.ssh/config alias), default
# <cluster>.alliancecan.ca. SAMPLES=1 also pulls gates_samples/, CKPT=1 also ckpt/ (large; off by
# default). Partial JSONs (--stop-after, preflight) are not pulled. With MFA, a ControlMaster entry
# in ~/.ssh/config makes it ask once per cluster.
set -euo pipefail
cd "$(dirname "$0")/.."

DEST=${1:-results}
dirs=(runs gates)
if [ -n "${SAMPLES:-}" ]; then dirs+=(gates_samples); fi
if [ -n "${CKPT:-}" ]; then dirs+=(ckpt); fi

for c in ${CLUSTERS:?set CLUSTERS, e.g. \"fir nibi\"}; do
    host_var=HOST_$c
    host=${!host_var:-$c.alliancecan.ca}
    for d in "${dirs[@]}"; do
        mkdir -p "$DEST/$d/$c"
        echo "== $c: $host:scratch/kda/$d/ -> $DEST/$d/$c/"
        rsync -a --exclude partial/ "$host:scratch/kda/$d/" "$DEST/$d/$c/"
    done
    mkdir -p "$DEST/ablation"  # H5 (scripts/submit_ablation.sh), once it has run on this cluster
    rsync -a "$host:scratch/kda/ablation.csv" "$DEST/ablation/$c.csv" 2>/dev/null \
        && echo "$c: ablation.csv -> $DEST/ablation/$c.csv" || echo "$c: no ablation.csv yet"
    echo "$c: $(find "$DEST/runs/$c" -maxdepth 1 -name '*.json' | wc -l | tr -d ' ') run JSONs"
done
