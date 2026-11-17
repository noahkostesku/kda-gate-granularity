#!/bin/bash
#SBATCH --job-name=kda-preflight
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# One-off GPU validation on a new cluster, and the kernel tests again after code changes
# Run from the repo root after scripts/setup_cluster.sh, with ACCOUNT set
#
# -> sbatch --account=$ACCOUNT scripts/gpu_preflight.sh                                   (everything)
# -> sbatch --account=$ACCOUNT --time=00:30:00 --export=ALL,TESTS_ONLY=1 scripts/gpu_preflight.sh   (tests only)
#
# a. the GPU kernel tests against the reference recurrence, then the full test suite
# b. G=1 and G=32 at the headline config for a few thousand steps, timing and time-to-learn
# c. throughput with 1, 2, 4 or 8 runs sharing the GPU (MPS=1 repeats it with NVIDIA MPS)
# d. time spent waiting for data, from b and c
# Ends with a short summary (scripts/preflight_report.py) that suggests the submit_array.sh settings
#
# Options: ESCAPE_STEPS [3000], BENCH_STEPS [300], PACKS ["1 2 4 8"], MPS=1, SKIP_TESTS=1,
# TESTS_ONLY=1, DRY_RUN=1 (print the commands only). Mail: put
# ${MAIL_USER:+--mail-user=$MAIL_USER --mail-type=END,FAIL} after sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

ESCAPE_STEPS=${ESCAPE_STEPS:-3000}
BENCH_STEPS=${BENCH_STEPS:-300}
PACKS=${PACKS:-"1 2 4 8"}
CPUS=${SLURM_CPUS_PER_TASK:-16}
PF=${SCRATCH:-$PWD/scratch}/kda/preflight
export TRITON_CACHE_DIR=${SLURM_TMPDIR:-/tmp}/triton
export FLA_DISABLE_BACKEND_DISPATCH=1

run() {  # print the command, and run it unless DRY_RUN
    echo "+ $*"
    if [ -z "${DRY_RUN:-}" ]; then "$@"; fi
}

source scripts/cluster.sh
if [ -z "${DRY_RUN:-}" ]; then
    source scripts/make_env.sh  # builds the env and prints its versions
    rm -rf "$PF"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

mkdir -p "$PF/logs"
COMMON=(model.backend=fla_chunk train.data_workers=2 "run.out_dir=$PF/runs" "run.ckpt_dir=$PF/ckpt" "run.gates_dir=$PF/gates" "run.gate_samples_dir=$PF/gates_samples")

# a. tolerance tests
if [ -z "${SKIP_TESTS:-}" ]; then
    echo "# a. tolerance tests"
    run python -m pytest -q -rs tests/test_reference_vs_fla.py 2>&1 | tee "$PF/logs/test_fla.log" || true
    run python -m pytest -q 2>&1 | tail -n 3 | tee "$PF/logs/test_all.log" || true
fi
if [ -n "${TESTS_ONLY:-}" ]; then exit 0; fi

# b. time-to-learn and speed at the headline config, one run on the GPU at a time
echo "# b. G=1 and G=32, $ESCAPE_STEPS steps of the base.yaml schedule, eval every 100"
for G in 1 32; do
    OMP_NUM_THREADS=2 run python src/train.py --config configs/base.yaml --stop-after "$ESCAPE_STEPS" \
        --set "${COMMON[@]}" model.G=$G train.eval_every=100 run.exp=pfescape \
        > "$PF/logs/escape_G$G.log" 2>&1 || echo "escape run G=$G failed: see $PF/logs/escape_G$G.log"
done

# c and d. throughput with K runs sharing the GPU (different seeds, no evaluation)
bench() {  # bench <tag>
    local tag=$1 K i
    for K in $PACKS; do
        echo "# c. K=$K $tag"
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

echo "# summary"
run python scripts/preflight_report.py "$PF/runs/partial" --budget 10000