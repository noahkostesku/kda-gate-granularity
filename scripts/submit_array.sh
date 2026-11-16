#!/bin/bash
# SLURM job array over a run manifest, up to K runs per GPU. On a login node, from the repo root,
# with a clean tree at the commit every cluster runs. Manifests are made on the laptop and copied
# to results/ here (see README):
#
#   export ACCOUNT=<your Slurm account>      (required, no default; see scripts/cluster.sh)
#   MANIFEST=results/manifest.csv scripts/submit_array.sh
#
# Settings from scripts/cluster.sh: CLUSTER, GPU, ACCOUNT, PROJECT_DIR, WHEELS, OUT (a GPU other
# than h100 needs ALLOW_NON_H100=1). Env overrides, defaults in brackets:
#   K [1]               runs at a time per GPU (packing gave no gain on a full H100, Fir preflight)
#   RUN_EST_S [540]     wall seconds of one run at that K (30k steps: pilot H=1 ~430 s, H=4 ~540 s)
#   TIME [03:00:00]     job time limit (keeps jobs in the <= 3 h partitions)
#   BUDGET_S [9000]     no run starts after elapsed + RUN_EST_S > BUDGET_S; keep it ~30 min under TIME
#   ROWS_PER_TASK [K * floor(BUDGET_S / RUN_EST_S)], CAP [all tasks at once]
#   DATA_WORKERS [2]    prefetch worker processes per run
#   CPUS [(DATA_WORKERS + 1) * K] (main process + workers per run), MEM [8G * K]
#   EXCLUDE (nodes to avoid, passed to sbatch --exclude, e.g. EXCLUDE=fc10512),
#   COMMIT (refuse unless HEAD is this commit: a sha or a tag, e.g. COMMIT=rescue-v1),
#   WARMUP_STEPS [3; 0 = none], MAX_REQUEUE [3],
#   POLL_S [10],
#   MAIL_USER [no default; unset = no mail] an address for one mail when the array ends or fails,
#   DRY_RUN=1 (print the sbatch line and the commands of the first and last task)
#
# Each task builds its env (scripts/make_env.sh; fails on a version or commit mismatch), fills the
# node-local Triton cache with one short warm-up process, then runs its slice of rows in K rolling
# slots: a free slot takes the next row while elapsed + RUN_EST_S <= BUDGET_S. Rows whose JSON
# exists are skipped; the rest start with --resume. Per process OMP_NUM_THREADS = CPUS/K. Outputs
# go to $OUT (= $SCRATCH/kda); at the end the final checkpoints and gate samples of finished runs
# are rsynced to $PROJECT_DIR (logged, never fatal). With rows left, the task requeues itself (at
# most MAX_REQUEUE times); 5 min before the time limit it requeues too (a run loses <= ckpt_every
# steps).
set -euo pipefail

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Submit (login node)
    source scripts/cluster.sh
    : "${MANIFEST:?set MANIFEST}"
    K=${K:-1}
    RUN_EST_S=${RUN_EST_S:-540}
    DATA_WORKERS=${DATA_WORKERS:-2}
    BUDGET_S=${BUDGET_S:-9000}
    ROWS_PER_TASK=${ROWS_PER_TASK:-$((K * (BUDGET_S / RUN_EST_S)))}
    if [ "$ROWS_PER_TASK" -lt "$K" ]; then ROWS_PER_TASK=$K; fi
    CPUS=${CPUS:-$(((DATA_WORKERS + 1) * K))}
    MEM=${MEM:-$((8 * K))G}
    TIME=${TIME:-03:00:00}
    MAIL_USER=${MAIL_USER:-}  # no default: no mail unless an address is given
    N=$(($(wc -l < "$MANIFEST") - 1))
    TASKS=$(((N + ROWS_PER_TASK - 1) / ROWS_PER_TASK))
    CAP=${CAP:-$TASKS}
    if [ $((CPUS % K)) -ne 0 ]; then echo "CPUS=$CPUS must be a multiple of K=$K" >&2; exit 1; fi

    EXPECT_COMMIT=$(git rev-parse HEAD)
    if [ -n "${COMMIT:-}" ] && [ "$EXPECT_COMMIT" != "$(git rev-parse "$COMMIT^{commit}")" ]; then
        echo "HEAD $EXPECT_COMMIT is not COMMIT=$COMMIT" >&2; exit 1
    fi
    if [ -z "${DRY_RUN:-}" ] && ! git diff --quiet HEAD; then
        echo "tracked files modified: commit first (jobs check HEAD == $EXPECT_COMMIT)" >&2; exit 1
    fi

    # warn if a task asks for more than one GPU's share of a node (slower to schedule, billed as
    # more). The share comes from scripts/cluster.sh, else from the node shape in sinfo.
    share_cpus=$CPUS_PER_GPU share_mem=${MEM_PER_GPU%G}
    if [ -z "$share_cpus" ]; then
        node=$(sinfo -h -N -o "%c %m %G" 2>/dev/null | grep -i "gpu:$GPU:" | head -n 1 || true)
        if [ -n "$node" ]; then
            read -r ncpu nmem gres <<< "$node"
            ngpu=$(sed -E "s/.*gpu:$GPU:([0-9]+).*/\1/" <<< "$gres")
            share_cpus=$((ncpu / ngpu)) share_mem=$((nmem / 1024 / ngpu))
        fi
    fi
    if [ -n "$share_cpus" ] && { [ "$CPUS" -gt "$share_cpus" ] || [ "${MEM%G}" -gt "$share_mem" ]; }; then
        echo "WARNING: $CPUS cpus / $MEM > one GPU's share ($share_cpus cpus / ${share_mem}G)" >&2
    fi

    echo "${CLUSTER:-?} $GPU: $N rows, $TASKS tasks x $ROWS_PER_TASK rows, K=$K, budget ${BUDGET_S}s" \
         "(run ~${RUN_EST_S}s), cap $CAP, $CPUS cpus, $MEM, commit ${EXPECT_COMMIT:0:12}"
    [ -n "${DRY_RUN:-}" ] || mkdir -p "$OUT/slurm"
    # shellcheck disable=SC2054  # --export=ALL,... is one argument
    CMD=(sbatch --account="$ACCOUNT" --job-name="kda-$(basename "$MANIFEST" .csv)"
         --gpus-per-node="$GPU:1" --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME"
         --array="0-$((TASKS - 1))%$CAP" --signal=B:USR1@300 --requeue --open-mode=append
         ${MAIL_USER:+--mail-user="$MAIL_USER" --mail-type=END,FAIL}
         ${EXCLUDE:+--exclude="$EXCLUDE"}
         --output="$OUT/slurm/%x_%A_%a.out"
         --export=ALL,REPO="$PWD",MANIFEST="$MANIFEST",K="$K",ROWS_PER_TASK="$ROWS_PER_TASK",RUN_EST_S="$RUN_EST_S",BUDGET_S="$BUDGET_S",DATA_WORKERS="$DATA_WORKERS",EXPECT_COMMIT="$EXPECT_COMMIT"
         "$0")
    if [ -n "${DRY_RUN:-}" ]; then
        echo "${CMD[@]}"
        for t in 0 $((TASKS - 1)); do
            echo "--- task $t:"
            SLURM_ARRAY_TASK_ID=$t SLURM_CPUS_PER_TASK=$CPUS REPO=$PWD MANIFEST=$MANIFEST K=$K \
                ROWS_PER_TASK=$ROWS_PER_TASK RUN_EST_S=$RUN_EST_S BUDGET_S=$BUDGET_S DRY_RUN=1 "$0"
        done
    else
        "${CMD[@]}"
    fi
    exit 0
fi

# Array task (compute node)
cd "$REPO"
source scripts/cluster.sh
DATA_WORKERS=${DATA_WORKERS:-2}
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / K))
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export TRITON_CACHE_DIR=${SLURM_TMPDIR:-/tmp}/triton   # node-local, shared by the pack
export FLA_DISABLE_BACKEND_DISPATCH=1                  # plain fla Triton kernels, no alt backends
if [ -z "${DRY_RUN:-}" ]; then
    source scripts/make_env.sh
    mkdir -p "$OUT/runs" "$OUT/ckpt" "$OUT/gates" "$OUT/gates_samples" "$OUT/logs"
fi

N=$(($(wc -l < "$MANIFEST") - 1))
FIRST=$((SLURM_ARRAY_TASK_ID * ROWS_PER_TASK))
LAST=$((FIRST + ROWS_PER_TASK - 1))
if [ "$LAST" -ge "$N" ]; then LAST=$((N - 1)); fi

row_name() {
    python3 -c "import csv,sys; print(list(csv.DictReader(open(sys.argv[1])))[int(sys.argv[2])]['run_name'])" "$MANIFEST" "$1"
}

run_row() {
    local row=$1 name=$2
    local cmd=(python src/train.py --manifest "$MANIFEST" --row "$row" --resume --set
               model.backend=fla_chunk "train.data_workers=$DATA_WORKERS"
               "run.out_dir=$OUT/runs" "run.ckpt_dir=$OUT/ckpt" "run.gates_dir=$OUT/gates"
               "run.gate_samples_dir=$OUT/gates_samples")
    if [ -n "${DRY_RUN:-}" ]; then
        echo "OMP_NUM_THREADS=$OMP_NUM_THREADS TRITON_CACHE_DIR=$TRITON_CACHE_DIR ${cmd[*]}"
    else
        echo "row $row $name: start $(date +%T)"
        "${cmd[@]}" > "$OUT/logs/$name.log" 2>&1 && echo "row $row $name: ok $(date +%T)" \
            || echo "row $row $name: exit $? $(date +%T) (see $OUT/logs/$name.log)"
    fi
}

requeue() {
    # SLURM stops every process of the task on requeue; runs resume from their last checkpoint
    echo "time limit near: requeueing task $SLURM_ARRAY_TASK_ID"
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
}
trap requeue USR1

echo "task $SLURM_ARRAY_TASK_ID (restart ${SLURM_RESTART_COUNT:-0}): rows $FIRST-$LAST, K=$K," \
     "OMP_NUM_THREADS=$OMP_NUM_THREADS, budget ${BUDGET_S}s, run ~${RUN_EST_S}s"

# Warm-up: one process, WARMUP_STEPS steps of the task's first row (train + one eval), so the Triton
# kernels are compiled into the shared TRITON_CACHE_DIR before K processes start at once. Throwaway
# outputs; a failed warm-up only costs the cache, the packed runs still start.
WARMUP_STEPS=${WARMUP_STEPS:-3}
if [ "$WARMUP_STEPS" -gt 0 ]; then
    WU=${SLURM_TMPDIR:-/tmp}/kda_warmup
    wcmd=(python src/train.py --manifest "$MANIFEST" --row "$FIRST" --stop-after "$WARMUP_STEPS" --set
          model.backend=fla_chunk train.data_workers=0 "train.eval_every=$WARMUP_STEPS"
          "run.out_dir=$WU/runs" "run.ckpt_dir=$WU/ckpt" "run.gates_dir=$WU/gates"
          "run.gate_samples_dir=$WU/gates_samples")
    if [ -n "${DRY_RUN:-}" ]; then
        echo "warm-up: OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TRITON_CACHE_DIR=$TRITON_CACHE_DIR ${wcmd[*]}"
    else
        echo "warm-up: $WARMUP_STEPS steps of row $FIRST $(date +%T)"
        OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK "${wcmd[@]}" \
            > "$OUT/logs/warmup_${SLURM_ARRAY_JOB_ID:-0}_$SLURM_ARRAY_TASK_ID.log" 2>&1 \
            && echo "warm-up: ok $(date +%T)" || echo "warm-up: exit $? $(date +%T) (continuing)"
        rm -rf "$WU"
    fi
fi

# Rolling slots: K runs at a time; a new run starts only if it can finish inside the budget.
for row in $(seq "$FIRST" "$LAST"); do
    name=$(row_name "$row")
    if [ -f "$OUT/runs/$name.json" ]; then
        echo "row $row $name: done, skipping"
        continue
    fi
    while [ "$(jobs -rp | wc -l)" -ge "$K" ]; do sleep "${POLL_S:-10}"; done  # a slot frees
    if [ $((SECONDS + RUN_EST_S)) -gt "$BUDGET_S" ]; then
        echo "budget: ${SECONDS}s + ${RUN_EST_S}s > ${BUDGET_S}s, starting no more rows (next: row $row)"
        break
    fi
    if [ -n "${DRY_RUN:-}" ]; then run_row "$row" "$name"; else run_row "$row" "$name" & fi
done
wait

# Archive: final checkpoints + gate samples of this task's finished runs (JSON exists) to /project.
# Logged, never fatal: on failure the files are still on $SCRATCH (rerun the rsync by hand).
LIST=${SLURM_TMPDIR:-/tmp}/kda_archive_${SLURM_ARRAY_TASK_ID}.txt
: > "$LIST"
LEFT=0
for row in $(seq "$FIRST" "$LAST"); do
    name=$(row_name "$row")
    if [ -f "$OUT/runs/$name.json" ] || [ -n "${DRY_RUN:-}" ]; then
        for f in "ckpt/$name.pt" "gates_samples/$name.npz"; do
            if [ -f "$OUT/$f" ] || [ -n "${DRY_RUN:-}" ]; then echo "$f" >> "$LIST"; fi
        done
    else
        LEFT=$((LEFT + 1))
    fi
done
acmd=(rsync -a --files-from="$LIST" "$OUT/" "$PROJECT_DIR/")
if [ -n "${DRY_RUN:-}" ]; then
    echo "archive: ${acmd[*]}  ($(wc -l < "$LIST") files: $(head -n 2 "$LIST" | tr '\n' ' ')...)"
elif [ ! -s "$LIST" ]; then
    echo "archive: no finished runs in rows $FIRST-$LAST"
elif "${acmd[@]}"; then
    echo "archive: $(wc -l < "$LIST") files -> $PROJECT_DIR $(date +%T)"
else
    echo "archive: rsync exit $? $(date +%T); files stay in $OUT (list: $LIST)"
fi

# Unfinished rows (budget reached, or a run crashed without a JSON): requeue, capped.
if [ "$LEFT" -gt 0 ] && [ -z "${DRY_RUN:-}" ]; then
    if [ "${SLURM_RESTART_COUNT:-0}" -lt "${MAX_REQUEUE:-3}" ]; then
        echo "$LEFT rows unfinished: requeueing task $SLURM_ARRAY_TASK_ID $(date +%T)"
        scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    else
        echo "$LEFT rows unfinished after ${SLURM_RESTART_COUNT} requeues: not requeueing (see logs)"
    fi
fi
