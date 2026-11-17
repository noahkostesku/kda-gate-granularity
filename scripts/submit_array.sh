#!/bin/bash
# Submits a run manifest as a SLURM job array, and runs each array task's rows
# Run from the repo root on a login node
#
# -> export ACCOUNT=def-<supervisor>
# -> MANIFEST=results/manifest.csv scripts/submit_array.sh
#
# Main settings (env variables, defaults in brackets)
#   K [1]               runs at once per GPU (the study used 1)
#   RUN_EST_S [540]     expected seconds per run, used to plan each task's time
#   TIME [03:00:00]     job time limit
#   BUDGET_S [9000]     no new run starts if it would end after this many seconds
#   DATA_WORKERS [2]    data-loading processes per run
#   DRY_RUN=1           print what would be submitted and run, without submitting
# Less common, see the code for defaults: ROWS_PER_TASK, CAP, CPUS, MEM, EXCLUDE, WARMUP_STEPS, MAX_REQUEUE, POLL_S, MAIL_USER
#
# Each task builds its env, compiles the GPU kernels once, runs its rows (skipping finished
# ones, resuming the rest from ckpts), copies finished checkpoints to $PROJECT_DIR, and
# requeues itself if rows are left or its time limit is near

set -euo pipefail

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # part 1, submit the array (login node)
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
    MAIL_USER=${MAIL_USER:-}  # no mail unless an address is given
    N=$(($(wc -l < "$MANIFEST") - 1))
    TASKS=$(((N + ROWS_PER_TASK - 1) / ROWS_PER_TASK))
    CAP=${CAP:-$TASKS}
    if [ $((CPUS % K)) -ne 0 ]; then echo "CPUS=$CPUS must be a multiple of K=$K" >&2; exit 1; fi

    # warn if a task asks for more than one GPU's share of a node, which is slower to schedule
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
         "(run ~${RUN_EST_S}s), cap $CAP, $CPUS cpus, $MEM"
    [ -n "${DRY_RUN:-}" ] || mkdir -p "$OUT/slurm"
    
    # shellcheck disable=SC2054  # --export=ALL,... is one argument
    CMD=(sbatch --account="$ACCOUNT" --job-name="kda-$(basename "$MANIFEST" .csv)"
         --gpus-per-node="$GPU:1" --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME"
         --array="0-$((TASKS - 1))%$CAP" --signal=B:USR1@300 --requeue --open-mode=append
         ${MAIL_USER:+--mail-user="$MAIL_USER" --mail-type=END,FAIL}
         ${EXCLUDE:+--exclude="$EXCLUDE"}
         --output="$OUT/slurm/%x_%A_%a.out"
         --export=ALL,REPO="$PWD",MANIFEST="$MANIFEST",K="$K",ROWS_PER_TASK="$ROWS_PER_TASK",RUN_EST_S="$RUN_EST_S",BUDGET_S="$BUDGET_S",DATA_WORKERS="$DATA_WORKERS"
         "$0")

    # a dry run prints the sbatch line and what the first and last task would run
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

# part 2, one array task (compute node)
cd "$REPO"
source scripts/cluster.sh
DATA_WORKERS=${DATA_WORKERS:-2}
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / K))
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export TRITON_CACHE_DIR=${SLURM_TMPDIR:-/tmp}/triton   # compiled kernels, on the node's own disk
export FLA_DISABLE_BACKEND_DISPATCH=1                  # always use fla's standard kernels
if [ -z "${DRY_RUN:-}" ]; then
    source scripts/make_env.sh
    mkdir -p "$OUT/runs" "$OUT/ckpt" "$OUT/gates" "$OUT/gates_samples" "$OUT/logs"
fi

# the manifest rows this task is responsible for
N=$(($(wc -l < "$MANIFEST") - 1))
FIRST=$((SLURM_ARRAY_TASK_ID * ROWS_PER_TASK))
LAST=$((FIRST + ROWS_PER_TASK - 1))
if [ "$LAST" -ge "$N" ]; then LAST=$((N - 1)); fi

# the run name of a manifest row
row_name() {
    python3 -c "import csv,sys; print(list(csv.DictReader(open(sys.argv[1])))[int(sys.argv[2])]['run_name'])" "$MANIFEST" "$1"
}

# train one row, resuming from its ckpt if it has one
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

# 5 mins before the time limit, requeue the task, and the runs resume from their ckpts
requeue() {
    echo "time limit near: requeueing task $SLURM_ARRAY_TASK_ID"
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
}
trap requeue USR1

echo "task $SLURM_ARRAY_TASK_ID (restart ${SLURM_RESTART_COUNT:-0}): rows $FIRST-$LAST, K=$K," \
     "OMP_NUM_THREADS=$OMP_NUM_THREADS, budget ${BUDGET_S}s, run ~${RUN_EST_S}s"

# warm-up, a few steps of the first row so the GPU kernels are compiled once before the runs start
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
        rm -rf "$WU" # warm-up outputs are thrown away
    fi
fi

# run the rows K at a time, skipping finished ones and starting a run only if it fits the budget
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

# copy finished runs' checkpoints and gate samples to $PROJECT_DIR, a failure is only logged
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

# rows left unfinished (out of time, or a run crashed), requeue up to MAX_REQUEUE times
if [ "$LEFT" -gt 0 ] && [ -z "${DRY_RUN:-}" ]; then
    if [ "${SLURM_RESTART_COUNT:-0}" -lt "${MAX_REQUEUE:-3}" ]; then
        echo "$LEFT rows unfinished: requeueing task $SLURM_ARRAY_TASK_ID $(date +%T)"
        scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    else
        echo "$LEFT rows unfinished after ${SLURM_RESTART_COUNT} requeues: not requeueing (see logs)"
    fi
fi
