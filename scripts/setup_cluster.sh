#!/bin/bash
# Run once per cluster, on a login node, from the repo root bash scripts/setup_cluster.sh
# Downloads the pinned fla-core wheel into $WHEELS and test-installs the GPU env
# Jobs build their own env on $SLURM_TMPDIR (make_env.sh), and nothing is kept here

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster.sh
set +u  # the module system reads unset variables
# shellcheck disable=SC2086  # MODULES is a list of modules
module load $MODULES
set -u

# the fla-core wheel pinned in requirements-gpu.lock, downloaded only if missing
FLA=$(grep '^fla-core==' requirements-gpu.lock)
echo "== $FLA wheel in $WHEELS"
mkdir -p "$WHEELS"
if ! ls "$WHEELS"/fla_core-"${FLA#*==}"-*.whl > /dev/null 2>&1; then
    python -m pip download -q --no-deps --only-binary :all: --index-url https://pypi.org/simple \
        "$FLA" -d "$WHEELS"
fi
ls "$WHEELS"/fla_core-"${FLA#*==}"-*.whl  # fails here if the download did not work

# a throwaway env from the lock, with make_env.sh's checks (GPU check skipped off SLURM)
echo "# test install from requirements-gpu.lock (make_env.sh checks)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ENV_ROOT=$tmp source scripts/make_env.sh
deactivate
