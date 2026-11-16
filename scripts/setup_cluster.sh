#!/bin/bash
# Once per cluster, on a LOGIN node (compute nodes have no internet), from the repo root:
#     bash scripts/setup_cluster.sh
# 1. Puts the fla-core wheel pinned in requirements-gpu.lock into $WHEELS (from PyPI if missing).
# 2. Test install: a throwaway env from the lock with scripts/make_env.sh and its checks (the GPU
#    check is skipped outside a SLURM job).
# Jobs build their own env per job on $SLURM_TMPDIR (scripts/make_env.sh); nothing is kept here.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster.sh
set +u  # Lmod reads unset variables
# shellcheck disable=SC2086  # MODULES is a list of modules
module load $MODULES
set -u

FLA=$(grep '^fla-core==' requirements-gpu.lock)
echo "== $FLA wheel in $WHEELS"
mkdir -p "$WHEELS"
if ! ls "$WHEELS"/fla_core-"${FLA#*==}"-*.whl > /dev/null 2>&1; then
    python -m pip download -q --no-deps --only-binary :all: --index-url https://pypi.org/simple \
        "$FLA" -d "$WHEELS"
fi
ls "$WHEELS"/fla_core-"${FLA#*==}"-*.whl

echo "== test install from requirements-gpu.lock (make_env.sh checks)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ENV_ROOT=$tmp source scripts/make_env.sh
deactivate
