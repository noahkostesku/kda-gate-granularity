#!/bin/bash
# Copies run records and gate summaries from each cluster here, one folder per cluster
#
# -> CLUSTERS="fir nibi narval" scripts/sync_results.sh [DEST] (DEST defaults to results)
#
# Optional, HOST_<cluster> for an ssh alias, SAMPLES=1 or CKPT=1 to also copy the large files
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
        rsync -a --exclude partial/ "$host:scratch/kda/$d/" "$DEST/$d/$c/"  # skip unfinished runs
    done
    mkdir -p "$DEST/ablation"  # H5 results, only on the cluster where the ablation ran
    rsync -a "$host:scratch/kda/ablation.csv" "$DEST/ablation/$c.csv" 2>/dev/null \
        && echo "$c: ablation.csv -> $DEST/ablation/$c.csv" || echo "$c: no ablation.csv yet"
    echo "$c: $(find "$DEST/runs/$c" -maxdepth 1 -name '*.json' | wc -l | tr -d ' ') run JSONs"
done
