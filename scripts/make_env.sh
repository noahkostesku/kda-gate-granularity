# Per-job GPU env on node-local disk (home is too slow for venvs). Sourced from the repo root by
# every job script, after scripts/cluster.sh:
#     source scripts/make_env.sh
# Builds $ENV_ROOT/env (default $SLURM_TMPDIR) from the Alliance wheelhouse (--no-index) with the
# exact versions in requirements-gpu.lock, plus fla-core from $WHEELS (--no-deps). Then fails the
# job unless fla.ops.kda imports, in a SLURM job the GPU is $EXPECT_GPU, and with EXPECT_COMMIT
# HEAD is that commit and the tracked tree is clean.
export PIP_DISABLE_PIP_VERSION_CHECK=1
_env=${ENV_ROOT:-${SLURM_TMPDIR:?make_env.sh: set ENV_ROOT or run inside a SLURM job}}/env
set +u  # Lmod reads unset variables
# shellcheck disable=SC2086  # MODULES is a list of modules
module load $MODULES
set -u
virtualenv --no-download -q "$_env"
source "$_env/bin/activate"

grep -v '^fla-core==' requirements-gpu.lock > "$_env/req.txt"
pip install -q --no-index -r "$_env/req.txt"
pip install -q --no-index --no-deps --find-links "$WHEELS" "$(grep '^fla-core==' requirements-gpu.lock)"

python - <<'PY'
import importlib.metadata as md, os, subprocess
import torch, triton
import fla.ops.kda  # noqa: F401
gpu = None
if os.environ.get("SLURM_JOB_ID"):
    assert torch.cuda.is_available(), "no CUDA device in this job"
    gpu = torch.cuda.get_device_name(0)
    assert os.environ["EXPECT_GPU"] in gpu, f"GPU {gpu!r}, expected {os.environ['EXPECT_GPU']}"
commit = os.environ.get("EXPECT_COMMIT")
if commit:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert head == commit, f"HEAD {head} != submitted commit {commit}"
    assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                       text=True).strip(), "tracked files modified since submit"
print(f"env OK: torch {torch.__version__}, triton {triton.__version__}, fla-core {md.version('fla-core')}, "
      f"cluster {os.environ.get('CC_CLUSTER')}, gpu {gpu}, commit {commit or '-'}")
PY
unset _env
