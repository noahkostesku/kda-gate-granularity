"""
Summarizes a gpu_preflight.sh run and suggests the submit_array.sh settings

-> python scripts/preflight_report.py <out_dir>/partial [--budget 10000]
"""
import argparse
import json
import re
import statistics
from pathlib import Path

MARGIN = 1.15  # safety factor on the estimated run time
FIXED_S = 120  # seconds per run for startup, the test set and the gate export


def main():
    """Print the speed of each preflight run and the suggested submit_array.sh settings"""

    parser = argparse.ArgumentParser()
    parser.add_argument("partial_dir")
    parser.add_argument("--budget", type=int, default=10000)
    parser.add_argument("--budget-s", type=int, default=9000)
    args = parser.parse_args()

    runs = [json.loads(p.read_text()) for p in sorted(Path(args.partial_dir).glob("*.json"))]
    print(f"GPU: {next((r['gpu'] for r in runs if r.get('gpu')), '?')}")

    # one run alone on the GPU, its speed and when it left chance
    for r in runs:
        if r["config"]["run"]["exp"] == "pfescape":
            s = r["s_per_step_steady"] or r["s_per_step"]
            print(f"G={r['config']['model']['G']}: {s:.4f} s/step, left chance at step "
                  f"{r['steps_to_leave_chance']}, data wait {r['data_wait_s_per_step'] / s:.1%}")

    # K runs sharing the GPU, runs per hour for each K
    packs = {}
    for r in runs:
        m = re.fullmatch(r"pfK(\d+)", r["config"]["run"]["exp"])
        if m:
            packs.setdefault(int(m.group(1)), []).append(r["s_per_step_steady"] or r["s_per_step"])
    best = None
    for K, speeds in sorted(packs.items()):
        s = statistics.mean(speeds)
        per_hour = len(speeds) * 3600 / (s * args.budget)
        print(f"K={K}: {s:.4f} s/step per run, {per_hour:.2f} runs/hour")
        if len(speeds) == K and (best is None or per_hour > best[0]):
            best = (per_hour, K, s)

    # the fastest complete pack sets K, and its speed sets the run-time estimate
    if best:
        _, K, s = best
        est = round(MARGIN * (s * args.budget + FIXED_S))
        print(f"submit_array.sh: K={K} RUN_EST_S={est} ROWS_PER_TASK={K * max(1, args.budget_s // est)}")


if __name__ == "__main__":
    main()
