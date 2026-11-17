# Builds the per-job GPU env on node-local disk
# Sourced from the repo root by every job script, after scripts/cluster.sh
#     source scripts/make_env.sh
# Installs the exact versions in requirements-gpu.lock, plus fla-core from $WHEELS, then
# check_env.py fails the job unless fla imports and the GPU is $EXPECT_GPU

export PIP_DISABLE_PIP_VERSION_CHECK=1
_env=${ENV_ROOT:-${SLURM_TMPDIR:?make_env.sh: set ENV_ROOT or run inside a SLURM job}}/env
set +u  # the module system reads unset variables
# shellcheck disable=SC2086  # MODULES is a list of modules
module load $MODULES
set -u
virtualenv --no-download -q "$_env"
source "$_env/bin/activate"

# everything from the cluster's wheelhouse except fla-core, which comes from $WHEELS
grep -v '^fla-core==' requirements-gpu.lock > "$_env/req.txt"
pip install -q --no-index -r "$_env/req.txt"
pip install -q --no-index --no-deps --find-links "$WHEELS" "$(grep '^fla-core==' requirements-gpu.lock)"

python scripts/check_env.py  # fails the job if the env or GPU is wrong
unset _env
