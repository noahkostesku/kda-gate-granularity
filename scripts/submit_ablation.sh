#!/bin/bash
#SBATCH --job-name=kda-ablation
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# H5 ablation (eval only) of the E2 G {16,32} x m {4,8} runs. From the repo root, with a clean tree
# at the commit the job should run, after `export ACCOUNT=<your Slurm account>` (required, no
# default; the job reads it too, through --export=ALL):
#
#   sbatch --account=$ACCOUNT --export=ALL,EXPECT_COMMIT=$(git rev-parse HEAD) scripts/submit_ablation.sh
#
# Mail when the job ends or fails: export MAIL_USER=<address> and put
#   ${MAIL_USER:+--mail-user=$MAIL_USER --mail-type=END,FAIL}
# after `sbatch` (bash; it expands to nothing when MAIL_USER is unset, so no mail is sent).
#
# DEV-14: the ablation runs on Narval A100, on the 32 final checkpoints copied from Fir (with their
# run JSONs and gate files; DEVIATIONS.md, DEV-14). Each run's baseline and ablated conditions
# are evaluated in one process on one GPU. There, add --gpus-per-node=a100:1, ALLOW_NON_H100=1 and
# RUNS_DIR / CKPT_DIR / GATES_DIR pointing at the copies.
#
# Reads $RUNS_DIR (JSONs, default $OUT/runs), $CKPT_DIR (default $OUT/ckpt; archived copies are in
# $PROJECT_DIR/ckpt) and $GATES_DIR (default $OUT/gates); writes $OUT/ablation.csv (resumable: runs
# already in it are skipped, so just resubmit after a timeout). Then on the laptop:
# scripts/sync_results.sh pulls it to results/ablation/<cluster>.csv, and
#   python scripts/run_ablation.py merge results/ablation/<cluster>.csv   -> results/ablation.csv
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
