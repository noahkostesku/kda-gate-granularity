"""Mock results in the exact runs.csv / ablation.csv / gates schema, for testing the analysis.

    python analysis/mock_runs.py --scenario effect|null --out <dir> [--rescue [--tail-h100]]

Writes <dir>/runs.csv (scripts/collect.py FIELDS, one row per run x band), <dir>/ablation.csv
(run_id, condition, band_id, acc_ablated, acc_baseline) and <dir>/gates/<run_id>.npz (Gmax runs
of E2, group_half_life only) for the main grid: E1, E2, E2ctrl, E3, uncued at d_k=32 (DEV-11).

effect  G* ~ m: macro acc loses 0.06 per halving of G below m (none at m=1, so H1 still holds);
        E3 H=4 is 0.08 below H=1; ablating the longest groups drops the long band far more;
        Gmax half-lives cluster at the lag bands. One run fails with a NaN loss.
null    no effect of G, H or ablation condition anywhere (small seed and run noise).
Both: seeds 6 and 7 never learn the bands >= b5 at any G (seed-paired bimodal failures).

--rescue (DEV-14): the E3 runs and the E2ctrl G=32 runs of seeds 4-7 are left out (their random
draws are still made, so every other row is unchanged), and the Narval A100 runs are added: E3a100,
E2a100 (H=1, G {4, 8, 16}, m {4, 8}) and E2ctrla100 (G {1, 32}, seeds 4-7), same effects as E3, E2
and E2ctrl. Without it the output is the registered H100-only grid.

--tail-h100 (DEV-15, with --rescue): the H100 E3 and E2ctrl G=32 seeds 4-7 runs are kept as well, on
cluster nibi, so both hardware sets exist. Every other row is the same as with --rescue alone.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect import FIELDS  # noqa: E402  (torch-free)

BANDS = [(16, 22), (28, 39), (48, 67), (82, 116), (141, 200), (244, 344), (420, 594), (724, 1024)]
M_BANDS = {1: [3], 2: [0, 7], 4: [0, 2, 5, 7], 8: list(range(8))}
SEEDS = range(8)
STEPS = 30000
CHANCE = 1 / 256
GMAX = 32


def grid():
    """(exp, task, H, d_k, G, bands, mixture, key_cue) for every main-grid cell."""
    cells = []
    for b in (0, 7):
        cells += [("E1", f"mtrb{b}", 1, 32, g, [b], "within", True) for g in (1, 8, 32)]
    for m, bands in M_BANDS.items():
        cells += [("E2", "mtr", 1, 32, g, bands, "within", True) for g in (1, 2, 4, 8, 16, 32)]
    cells += [("E2ctrl", "mtr", 1, 32, g, M_BANDS[4], "between", True) for g in (1, 4, 32)]
    for m in (4, 8):
        cells += [("E3", "mtr", 4, 16, g, M_BANDS[m], "within", True) for g in (1, 2, 4)]
    cells += [("uncued", "mtr", 1, 32, g, M_BANDS[4], "within", False) for g in (1, 4, 32)]
    return cells


def rescue_grid():
    """(exp, task, H, d_k, G, bands, mixture, key_cue, seeds) for the DEV-14 A100 cells."""
    cells = []
    for m in (4, 8):
        cells += [("E3a100", "mtr", 4, 16, g, M_BANDS[m], "within", True, SEEDS) for g in (1, 2, 4)]
    for m in (4, 8):
        cells += [("E2a100", "mtr", 1, 32, g, M_BANDS[m], "within", True, SEEDS)
                  for g in (4, 8, 16)]
    cells += [("E2ctrla100", "mtr", 1, 32, g, M_BANDS[4], "between", True, range(4, 8))
              for g in (1, 32)]
    return cells


def band_accs(scenario, exp, H, G, bands, mixture, seed, rng, seed_fx):
    """Per-band test accuracies of one mock run under the scenario."""
    m = len(bands)
    exp = exp.removesuffix("a100")  # DEV-14 rescue runs: same effects as the originals
    penalty = 0.0
    if scenario == "effect":
        if exp in ("E2", "E3", "uncued") and mixture == "within" and G * H < m:
            penalty = 0.06 * np.log2(m / (G * H))
        if exp == "E3":
            penalty += 0.08
    accs = 0.965 - penalty + seed_fx[seed] + rng.normal(0, 0.006, size=m)
    if seed in (6, 7):  # bimodal: long bands never learned, at every G
        accs = np.where(np.array(bands) >= 5, CHANCE + rng.uniform(0, 0.002, size=m), accs)
    return np.clip(accs, 0.0, 1.0)


def make(scenario: str, out: Path, rescue: bool = False, tail_h100: bool = False):
    """Write runs.csv, ablation.csv and gates/ for one scenario under out."""
    rng = np.random.default_rng([4451, scenario == "effect"])
    seed_fx = rng.normal(0, 0.012, size=len(SEEDS))
    rows, ablation, gates = [], [], []
    h100 = [(c, SEEDS, "NVIDIA H100 80GB HBM3", None) for c in grid()]
    a100 = [(c[:-1], c[-1], "NVIDIA A100-SXM4-40GB", "narval")
            for c in (rescue_grid() if rescue else [])]
    for (exp, task, H, d_k, G, bands, mixture, key_cue), seeds, gpu, cluster in h100 + a100:
        for seed in seeds:
            run_id = f"{exp}_{task}-m{len(bands)}_H{H}dk{d_k}_G{G}_lr3e-3_s{seed}_a1"
            accs = band_accs(scenario, exp, H, G, bands, mixture, seed, rng, seed_fx)
            failed = scenario == "effect" and (exp, G, len(bands), seed) == ("E2", 2, 8, 3)
            if failed:
                accs = np.full(len(bands), CHANCE)
            speedup = 1 + np.log2(G) if scenario == "effect" else 1.0  # finer gates learn faster
            leave = [None if a < 0.05 else int(rng.integers(5, 200) * 100 / speedup) for a in accs]
            tail = exp == "E3" or (exp == "E2ctrl" and G == 32 and seed >= 4)
            if rescue and tail and not tail_h100:
                continue  # DEV-14: rerun on A100
            run = {"run_id": run_id, "exp": exp, "git_sha": "0" * 40, "prereg_tag": "mock",
                   "fla_commit": "fla-core==0.6.0@413ad2c", "backend": "fla_chunk", "H": H,
                   "d_k": d_k, "G": G, "m": len(bands), "mixture": mixture, "key_cue": key_cue,
                   "load_N": 128, "seed": seed, "lr": 0.003, "steps": STEPS,
                   "tokens_seen": STEPS * 64 * 1280, "val_acc_final": float(np.mean(accs)),
                   "train_loss_final": float("nan") if failed else 1.0,
                   "steps_to_80": None,
                   "steps_to_leave_chance": max((s for s in leave if s), default=None),
                   "median_alpha": 0.98, "failed": failed,
                   "failure_reason": "non-finite loss at step 1234" if failed else None,
                   "wall_s": 431.0, "gpu": gpu,
                   "cluster": cluster or ("nibi" if (seed >= 5 or (rescue and tail)) else "fir"),
                   "peak_mem_gb": 2.9, "n_attempts": 2 if failed else 1}
            for b, a, s in zip(bands, accs, leave):
                rows.append({**run, "band_id": b, "lag_lo": BANDS[b][0], "lag_hi": BANDS[b][1],
                             "test_acc": float(a), "n_queries": 256000 // len(bands),
                             "steps_to_80_band": None, "steps_to_leave_chance_band": s})
            if exp == "E2" and G >= 16 and len(bands) >= 4:
                for cond, drop_long in (("long", 0.40), ("random", 0.10), ("short", 0.02)):
                    for b, a in zip(bands, accs):
                        drop = (drop_long if (scenario == "effect" and b == max(bands)) else 0.05)
                        drop = max(0.0, drop + rng.normal(0, 0.02))
                        ablation.append({"run_id": run_id, "condition": cond, "band_id": b,
                                         "acc_ablated": float(max(0.0, a - drop)),
                                         "acc_baseline": float(a)})
            if exp == "E2" and G == GMAX:
                gates.append((run_id, bands, G))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(out / "ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "condition", "band_id", "acc_ablated",
                                          "acc_baseline"])
        w.writeheader()
        w.writerows(ablation)
    (out / "gates").mkdir(exist_ok=True)
    for run_id, bands, G in gates:
        if scenario == "effect":  # groups spread over the run's bands, near each band's centre
            centres = np.log([np.sqrt(BANDS[b][0] * BANDS[b][1]) for b in bands])
            log_hl = centres[np.arange(2 * G) % len(bands)] + rng.normal(0, 0.12, 2 * G)
        else:
            log_hl = rng.normal(np.log(69), 0.5, 2 * G)
        np.savez_compressed(out / "gates" / f"{run_id}.npz", run_id=np.asarray(run_id),
                            G=np.int64(G), d_k=np.int64(32), n_heads=np.int64(1),
                            n_layers=np.int64(2),
                            group_half_life=np.exp(log_hl).reshape(2, 1, G))
    n_runs = len({r["run_id"] for r in rows})
    print(f"{scenario}: {n_runs} runs, {len(rows)} rows, {len(ablation)} ablation rows, "
          f"{len(gates)} gate files -> {out}")


def main():
    """Parse the command line and write the mock data."""
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=["effect", "null"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rescue", action="store_true", help="DEV-14: E3 and E2ctrl G32 s4-7 on A100")
    p.add_argument("--tail-h100", action="store_true",
                   help="DEV-15 (with --rescue): keep the H100 E3 / E2ctrl G32 s4-7 runs too, on "
                        "nibi")
    a = p.parse_args()
    if a.tail_h100 and not a.rescue:
        p.error("--tail-h100 needs --rescue")
    make(a.scenario, Path(a.out), a.rescue, a.tail_h100)


if __name__ == "__main__":
    main()
