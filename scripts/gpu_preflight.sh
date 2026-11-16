#!/bin/bash
#SBATCH --job-name=kda-preflight
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# One-off validation: the first GPU job on a new cluster, and TESTS_ONLY=1 after code changes.
# From the repo root, after scripts/setup_cluster.sh and `export ACCOUNT=<your Slurm account>`
# (required, no default; the job reads it too, through sbatch's default --export=ALL):
#
#   sbatch --account=$ACCOUNT scripts/gpu_preflight.sh                   (pilot cluster: everything)
#   sbatch --account=$ACCOUNT --time=00:30:00 --export=ALL,TESTS_ONLY=1 scripts/gpu_preflight.sh
#                                                                       (other clusters: a only)
#   Mail when the job ends or fails: export MAIL_USER=<address> and put
#     ${MAIL_USER:+--mail-user=$MAIL_USER --mail-type=END,FAIL}
#   after `sbatch` (bash; it expands to nothing when MAIL_USER is unset, so no mail is sent).
#   (or inside salloc --gpus-per-node=h100:1 --cpus-per-task=16 --mem=64G: bash scripts/gpu_preflight.sh)
#   Non-H100 (opt-in, DEV): add --gpus-per-node=<gpu>:1 and GPU=<gpu>,ALLOW_NON_H100=1 to --export.
#
#   a. reference-vs-fla tolerance tests, then the full suite
#   b. G=1 and G=d_k=32 at the base.yaml config (m=4, N=128; the Fir preflight ran
#      G=1/64 at d_k=64, N=32, before DEV-11), fla_chunk, eval every 100 steps,
#      3000 steps of the base.yaml schedule (30k since DEV-13): steps_to_leave_chance, s/step, eval cost
#   c. throughput at K in {1,2,4,8} packed runs (G=8, 300 steps each): runs/hour; MPS=1 repeats with MPS
#   d. data-wait time per step (from b and c)
# Prints one summary table at the end (scripts/preflight_report.py), ending in the K / RUN_EST_S /
# ROWS_PER_TASK line for submit_array.sh; paste it back.
# Env: ESCAPE_STEPS (3000), BENCH_STEPS (300), PACKS ("1 2 4 8"), MPS=1, DRY_RUN=1 (print the
#      commands only), SKIP_TESTS=1, TESTS_ONLY=1 (a only). Settings from scripts/cluster.sh; the env
#      is built per job on $SLURM_TMPDIR by scripts/make_env.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

ESCAPE_STEPS=${ESCAPE_STEPS:-3000}
BENCH_STEPS=${BENCH_STEPS:-300}
PACKS=${PACKS:-"1 2 4 8"}
CPUS=${SLURM_CPUS_PER_TASK:-16}
PF=${SCRATCH:-$PWD/scratch}/kda/preflight
export TRITON_CACHE_DIR=${SLURM_TMPDIR:-/tmp}/triton
export FLA_DISABLE_BACKEND_DISPATCH=1

run() {  # print, and execute unless DRY_RUN
    echo "+ $*"
    if [ -z "${DRY_RUN:-}" ]; then "$@"; fi
}

source scripts/cluster.sh
if [ -z "${DRY_RUN:-}" ]; then
    source scripts/make_env.sh  # prints torch/triton/fla-core, cluster, gpu
    rm -rf "$PF"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

mkdir -p "$PF/logs"
COMMON=(model.backend=fla_chunk train.data_workers=2 "run.out_dir=$PF/runs" "run.ckpt_dir=$PF/ckpt"
        "run.gates_dir=$PF/gates" "run.gate_samples_dir=$PF/gates_samples")

# a. tolerance tests
if [ -z "${SKIP_TESTS:-}" ]; then
    echo "== a. tolerance tests"
    run python -m pytest -q -rs tests/test_reference_vs_fla.py 2>&1 | tee "$PF/logs/test_fla.log" || true
    run python -m pytest -q 2>&1 | tail -n 3 | tee "$PF/logs/test_all.log" || true
fi
if [ -n "${TESTS_ONLY:-}" ]; then exit 0; fi

# b. leaving chance at the headline config, one run alone on the GPU at a time
echo "== b. G=1 and G=32, $ESCAPE_STEPS steps of the base.yaml schedule, eval every 100"
for G in 1 32; do
    OMP_NUM_THREADS=2 run python src/train.py --config configs/base.yaml --stop-after "$ESCAPE_STEPS" \
        --set "${COMMON[@]}" model.G=$G train.eval_every=100 run.exp=pfescape \
        > "$PF/logs/escape_G$G.log" 2>&1 || echo "escape run G=$G failed: see $PF/logs/escape_G$G.log"
done

# c/d. throughput with K packed runs (distinct seeds, no evals inside the window)
bench() {  # bench <tag>
    local tag=$1 K i
    for K in $PACKS; do
        echo "== c. K=$K $tag"
        for i in $(seq 0 $((K - 1))); do
            OMP_NUM_THREADS=$((CPUS / K > 0 ? CPUS / K : 1)) run python src/train.py \
                --config configs/base.yaml --stop-after "$BENCH_STEPS" \
                --set "${COMMON[@]}" model.G=8 run.seed=$((100 + i)) train.eval_every=100000 \
                run.exp="pfK${K}${tag}" > "$PF/logs/K${K}${tag}_$i.log" 2>&1 &
        done
        wait
    done
}
bench ""
if [ -n "${MPS:-}" ]; then
    export CUDA_MPS_PIPE_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps_pipe CUDA_MPS_LOG_DIRECTORY=${SLURM_TMPDIR:-/tmp}/mps_log
    run mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    run nvidia-cuda-mps-control -d
    bench mps
    if [ -z "${DRY_RUN:-}" ]; then echo quit | nvidia-cuda-mps-control; fi
fi

echo "== summary"
run python scripts/preflight_report.py "$PF/runs/partial" --budget 10000
