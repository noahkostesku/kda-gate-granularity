#!/bin/bash
#SBATCH --job-name=kda-ablation
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# The H5 ablation (evaluation only) of the E2 G {16, 32} x m {4, 8} runs, from the repo root
#
# -> sbatch --account=$ACCOUNT scripts/submit_ablation.sh
#
# Reads the run records, ckpts and gate files from RUNS_DIR, CKPT_DIR and GATES_DIR (default
# under $OUT) and writes $OUT/ablation.csv. It skips runs already done, so resubmit after a timeout.
# The study ran it on Narval A100 (DEV-14), with --gpus-per-node=a100:1 and ALLOW_NON_H100=1.
# DRY_RUN=1 prints the command only.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/cluster.sh
export TRITON_CACHE_DIR=${SLURM_TMPDIR:-/tmp}/triton
export FLA_DISABLE_BACKEND_DISPATCH=1
RUNS_DIR=${RUNS_DIR:-$OUT/runs}
CKPT_DIR=${CKPT_DIR:-$OUT/ckpt}
GATES_DIR=${GATES_DIR:-$OUT/gates}

cmd=(python scripts/run_ablation.py run --runs "$RUNS_DIR" --ckpt-dir "$CKPT_DIR"
     --gates-dir "$GATES_DIR" --out "$OUT/ablation.csv" --backend fla_chunk)
if [ -n "${DRY_RUN:-}" ]; then
    echo "${cmd[*]}"
    exit 0
fi
source scripts/make_env.sh
"${cmd[@]}"
