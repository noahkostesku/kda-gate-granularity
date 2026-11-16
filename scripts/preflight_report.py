"""Summarize scripts/gpu_preflight.sh: partial run JSONs (train.py --stop-after) -> tables.

    python scripts/preflight_report.py <out_dir>/partial [--budget 10000]

Escape runs (exp pfescape): steps_to_leave_chance (macro and slowest band: the pilot budget is
>= 3x the slowest band's escape), val acc, s/step, eval and data-wait cost.
Pack runs (exp pfK<K>[mps]): steady s/step per run and runs/hour = K * 3600 / (s/step * budget).
Data wait is flagged above 5% of the step time.
Last line: the submit_array.sh sizing. K = the pack (no MPS, all runs finished) with the most
runs/hour; RUN_EST_S = 1.15 * (packed s/step * budget * (1 + eval overhead of the escape runs at
eval_every 500) + 120 s for startup, test and gates), an estimate; ROWS_PER_TASK = K *
floor(BUDGET_S / RUN_EST_S).
"""
import argparse
import json
import re
import statistics
from pathlib import Path

WAIT_FLAG = 0.05
MAIN_EVAL_EVERY = 500  # base.yaml
RUN_EST_MARGIN = 1.15  # RUN_EST_S safety factor
RUN_EST_FIXED_S = 120  # startup, test eval and gate export per run


def pct(x):
    """0.123 -> '12.3%'."""
    return f"{100 * x:.1f}%"


def slowest_band(per_band: dict) -> str:
    """'b<band>:<step>' for the band that left chance last, or 'never(b..)' if some never did."""
    never = [b for b, step in per_band.items() if step is None]
    if never:
        return "never(" + ",".join(f"b{b}" for b in never) + ")"
    if not per_band:
        return "-"
    b = max(per_band, key=per_band.get)
    return f"b{b}:{per_band[b]}"


def main():
    """Parse the command line and print the preflight tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("partial_dir")
    parser.add_argument("--budget", type=int, default=10000, help="steps per full run")
    parser.add_argument("--budget-s", type=int, default=9000, help="submit_array.sh BUDGET_S")
    args = parser.parse_args()

    runs = [json.loads(p.read_text()) for p in sorted(Path(args.partial_dir).glob("*.json"))]
    gpu = next((r["gpu"] for r in runs if r.get("gpu")), "?")
    cluster = next((r["cluster"] for r in runs if r.get("cluster")), "?")
    print(f"GPU: {gpu}  cluster: {cluster}")

    print("\nb. leaving chance (headline config, alone on the GPU)")
    print(f"{'G':>3} {'steps':>6} {'leave_chance':>12} {'slowest_band':>14} "
          f"{'val_acc_last':>12} {'s/step':>8} {'first_step_s':>12} {'eval_s/eval':>11} "
          f"{'eval_ovh':>8} {'data_wait':>9}")
    main_ovh = []
    for r in runs:
        if r["config"]["run"]["exp"] != "pfescape":
            continue
        s = r["s_per_step_steady"] or r["s_per_step"]
        every = r["config"]["train"]["eval_every"]
        ovh = r["eval_s_per_eval"] / (every * s) if r["eval_s_per_eval"] else 0.0
        main_ovh.append(ovh * every / MAIN_EVAL_EVERY)
        wait = r["data_wait_s_per_step"] / s
        acc = r["val_curve"][-1]["acc"] if r["val_curve"] else float("nan")
        slowest = slowest_band(r.get("steps_to_leave_chance_per_band", {}))
        print(f"{r['config']['model']['G']:>3} {r['steps_done']:>6} "
              f"{str(r['steps_to_leave_chance']):>12} {slowest:>14} {acc:>12.3f} {s:>8.4f} "
              f"{r['first_step_s']:>12.1f} {r['eval_s_per_eval'] or 0:>11.3f} {pct(ovh):>8} "
              f"{pct(wait):>9}{'  <-- data wait' if wait > WAIT_FLAG else ''}")

    print(f"\nc/d. packed throughput (G=8, budget {args.budget} steps)")
    print(f"{'pack':>8} {'K':>2} {'s/step/run':>10} {'runs/hour':>9} {'first_step_s':>12} "
          f"{'data_wait':>9} {'rss_gb/run':>10} {'gpu_gb/run':>10}")
    packs = {}
    for r in runs:
        m = re.fullmatch(r"pfK(\d+)(\w*)", r["config"]["run"]["exp"])
        if m:
            packs.setdefault((m.group(2), int(m.group(1))), []).append(r)
    best = None  # (runs/hour, K, s/step)
    for (tag, K), rs in sorted(packs.items()):
        s = statistics.mean(r["s_per_step_steady"] or r["s_per_step"] for r in rs)
        if not tag and len(rs) == K and (best is None or len(rs) * 3600 / s > best[0]):
            best = (len(rs) * 3600 / s, K, s)
        wait = max(r["data_wait_s_per_step"] / (r["s_per_step"] or 1) for r in rs)
        label = f"K{K}{tag}"
        note = "" if len(rs) == K else f"  (only {len(rs)}/{K} runs finished)"
        print(f"{label:>8} {K:>2} {s:>10.4f} {len(rs) * 3600 / (s * args.budget):>9.2f} "
              f"{max(r['first_step_s'] for r in rs):>12.1f} {pct(wait):>9} "
              f"{max(r['peak_rss_gb'] for r in rs):>10.2f} "
              f"{max(r['peak_mem_gb'] for r in rs):>10.2f}"
              f"{'  <-- data wait' if wait > WAIT_FLAG else ''}{note}")

    if best:
        _, K, s = best
        ovh = max(main_ovh, default=0.0)
        est = round(RUN_EST_MARGIN * (s * args.budget * (1 + ovh) + RUN_EST_FIXED_S))
        rows_per_task = K * max(1, args.budget_s // est)
        print(f"\nsubmit_array.sh: K={K} RUN_EST_S={est} ROWS_PER_TASK={rows_per_task}"
              f"  (BUDGET_S={args.budget_s}, eval overhead {pct(ovh)})")


if __name__ == "__main__":
    main()
