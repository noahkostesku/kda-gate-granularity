# kda-gate-granularity

**How fine-grained should forgetting be in delta-rule linear attention?**

## Contents

- [The study](#the-study)
- [Results](#results)
- [Repository layout](#repository-layout)
- [What's in results/](#whats-in-results)
- [Reproduce the analysis](#reproduce-the-analysis)
- [Retrain the models](#retrain-the-models)
- [Raw run data](#raw-run-data)
- [Pre-registration and deviations](#pre-registration-and-deviations)
- [Authors and license](#authors-and-license)

## The study

Kimi Delta Attention (KDA) stores a matrix memory that fades at a learned rate, with one fade rate ("decay gate") per key channel. Gated DeltaNet uses one per head. We treat **G, the number of independent decay gates per head**, as a dial between the two (G = 1, 2, 4, 8, 16, 32 at a key width of 32), and ask whether finer gates help because a sequence needs several memory timescales at once, or only because they add capacity.

The models are small (2 layers, about 0.65 M parameters), trained from scratch on a synthetic recall task where key–value pairs must be remembered over lags of 16 to 1,024 tokens. The hypotheses, outcomes, margins and analysis code were fixed in a [pre-registration](prereg-v1.md) before the main runs. The data cover 479 runs: 336 registered, 104 A100 reruns and 39 pilot runs.

## Results

In this synthetic setting, we found no clear benefit from decay finer than one gate per head.

- **H1 is confirmed:** With one lag band, one gate per head was non-inferior to 32 (margin 4.25 points). On the longest band it scored 94.1 % against 46.5 %, though some of the 32-gate runs were still improving when training ended
- **H2a is not confirmed:** More lag bands per sequence did not make finer gates more useful (interaction near zero, p = 0.97)
- **H2b is not confirmed (inconclusive):** With one band per sequence, G = 1 and G = 32 differed by about 1 point, but equivalence could not be shown: seed-to-seed variation was much larger than the pilot suggested, so the test was underpowered ([DEVIATIONS.md](DEVIATIONS.md), observation c)
- **H3b is supported:** At the same number of decay rates per layer, four heads beat one head by 7 to 15 points. The four-head models also have twice the key and value width and about 4 % more parameters, so this shows that layout matters, not that head count alone does
- **H5 is confirmed:** In the ablated runs (G = 16 and 32, with 4 and 8 lag bands), switching off the 20 % longest-lived gate groups cost 43 points on the longest band, against 30 for a random 20 % and 20 for the shortest-lived
- **H4 is exploratory:** The learned half-lives generally did not line up with the lag bands

All numbers are in [`results/final/`](results/final/); the verdicts are in [`results/final/analysis/tables/verdicts.csv`](results/final/analysis/tables/verdicts.csv).

## Repository layout

```
src/              model and training code (CPU or GPU)
  model.py          the KDA layer with G gates per head, and the language model around it
  reference.py      the KDA recurrence in plain PyTorch (with a CPU backend + ground truth for the GPU kernels)
  tasks.py          the multi-timescale recall task, which is fixed test sets with SHA-256 hashes
  conditions.py     registry of task conditions (fixes each test set's seed)
  data.py           training batches determined by (seed, step)
  evaluate.py       accuracy per lag band on the hash-checked test set
  gates.py          gate statistics, half-lives and the H5 ablation
  train.py          config handling, training loop, run records, checkpoints
configs/          base.yaml (headline settings) and exp/*.yaml (one per experiment)
scripts/          building, running and collecting the runs
  make_grid.py,                              run manifests
  setup_cluster.sh, make_env.sh, cluster.sh,
  gpu_preflight.sh, preflight_report.py,
  submit_array.sh, submit_ablation.sh,
  sync_results.sh, check_env.py                    SLURM jobs on the Alliance clusters
  collect.py, run_ablation.py                 run records -> CSV (the H5 ablation)
  dev15_cutoff.py                             primary/replication cutoff record (DEV-15)
  make_test_set_hashes.py                     the pinned hashes
analysis/
  reproduce.py      one command that rebuilds the reported outputs
  stats.R           every test and verdict (frozen (prereg.md §10))
  figures.py        the planned figures (frozen (prereg.md §10))
  paper.mplstyle    the figure style; the text is Inter Regular, bundled in fonts/
  exploratory/      post hoc scripts (not pre-registered)
tests/            pytest suite + fixtures/ pins test-set hashes
paper/            LaTeX source of the paper
results/          see below
results-data-v2.tar.gz  the raw run records, see below
prereg-v1.md      the pre-registration as registered (2026-11-01), an exact copy below a release note
prereg.md         a reworded copy of it, easier to read, not the registered text
DEVIATIONS.md     every change from the registered design, with reasons
LICENSE           MIT, for the code
LICENSE-CC-BY-4.0.txt  CC BY 4.0, for the paper, figures and data
```

## What's in results/

| Path | Contents |
|---|---|
| `final/runs.csv`, `final/ablation.csv` | The data, one row per run × lag band, and the H5 ablation. |
| `final/analysis/` | Statistics (`results.json`, `h4_gmm.json`), `tables/` and the five result figures. |
| `final/exploratory/` | Post hoc: data behind Figs. 7, A1 and A2, the seed-level checks of H3 and H5, the check without the pilot repeats, the kernel-range check, and the outputs removed by DEV-19 (`dev19_dropped_*`). |
| `gates/` | Learned gate summary of every run, by cluster, `fir/` and `nibi/` (H100), `narval/` (A100). |
| `manifest*.csv` | The registered grid (main 312 runs, uncued 24), the A100 grid (104) and two resubmission lists. |
| `dev15_cutoff.json`, `dev15_listing_*.txt` | Which runs existed at the cutoff that chose primary vs replication data (DEV-15). |
| `pilot/` | The pre-registered pilot record (its rows are also in `final/runs.csv`). |

Figure numbers follow the paper. Figs. 1 and 2 were drawn in design software. Model checkpoints are not included because of their size.

## Reproduce the analysis

Needs Python 3.11 and R ≥ 4 with four packages. No GPU; under a minute once installed.

```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-cpu.txt -r requirements-analysis.txt
Rscript -e 'install.packages(c("lme4", "survival", "boot", "jsonlite"), repos = "https://cloud.r-project.org")'
python analysis/reproduce.py
```

This runs `stats.R` (all tests, tables and verdicts), `figures.py` and the exploratory diagnostics, writing to `analysis/out/`. The diagnostics need the [raw run data](#raw-run-data) and are skipped without it.

To check against the committed outputs:

```
python analysis/reproduce.py --out results/final
git status --short results/final
```

With R 4.3.2 and lme4 2.0.1 (the versions recorded in `results.json`) and matplotlib 3.11.2, every table, JSON and result figure is byte-identical. Other versions may differ in the last digits, or in the pixels of the figure PNGs.

To read the outputs: find a hypothesis in `tables/verdicts.csv`, then its tests in `tables/tests.csv`; the verdict rules are in [prereg.md](prereg.md) §2.

Not covered by `reproduce.py`:
- **Seed-level and pilot-repeat checks** (post hoc): `Rscript analysis/exploratory/<name>.R` for `h3_seed_clustered`, `h5_seed_clustered` and `pilot_repeat_sensitivity`. They rewrite their CSVs in `results/final/exploratory/` and the matching `paper/numbers_*.tex`.
- **Outputs removed by DEV-19** (`dev19_dropped_*`): copied from the earlier analysis output; the current `stats.R` does not make them.
- **`paper/numbers.tex`**: generated from `results/final/` by a script that is not in this repository.
- **Kernel-range check**: needs the model checkpoints. `python analysis/exploratory/kernel_range_check.py --ckpt-dir <folder>`
- **Method schematics** (Figs. 1–2): drawn by hand.

**Tests:** `pytest -q` (CPU, about a minute). The GPU kernel tests skip without CUDA. Last run with torch 2.15.0; if a newer torch fails to import, install that version.

## Retrain the models

**Quick check on a laptop (CPU, ~5 minutes):**

```
pip install -r requirements-cpu.txt
python src/train.py --config configs/exp/cpu_smoke.yaml
```

It passes if both lag bands exceed 20 % test accuracy. Any setting can be overridden, e.g. `--set train.steps=20`.

**One study run** (NVIDIA GPU, `requirements-gpu.lock`, ~8 minutes on an H100):

```
python src/train.py --config configs/exp/e2.yaml \
    --set task.band_ids=[0,2,5,7] model.G=1 run.seed=0 model.backend=fla_chunk
```

Compare with that run's rows in `results/final/runs.csv`. On the same GPU model and environment our reruns were bit-identical; across GPU models expect agreement within seed noise.

**The full grid** ran as SLURM job arrays on Digital Research Alliance of Canada clusters (Fir and Nibi H100, Narval A100); the scripts are kept as the record of how the runs were made. Set `ACCOUNT` (your Slurm account, required) and optionally `MAIL_USER`, then:

1. `bash scripts/setup_cluster.sh`: once per cluster, installs the pinned environment.
2. `sbatch --account=$ACCOUNT --time=00:30:00 --export=ALL,TESTS_ONLY=1 scripts/gpu_preflight.sh`: GPU kernel tests.
3. `python scripts/make_grid.py main` (and `uncued`, `rescue`): writes the manifests, identical to the committed ones.
4. `MANIFEST=results/manifest.csv scripts/submit_array.sh`: submits the runs (they resume and requeue automatically).
5. `CLUSTERS="fir nibi narval" scripts/sync_results.sh`, then `python scripts/collect.py --runs results/runs/fir results/runs/nibi results/runs/narval --out results/final/runs.csv`.
6. H5 ablation: `scripts/submit_ablation.sh` (command in its header), then `python scripts/run_ablation.py merge results/ablation/<cluster>.csv --out results/final/ablation.csv`.

The main grid ran on Fir (H100). The 52 E3 and E2-ctrl runs were also run on Narval A100 (DEV-14) and on Nibi H100 (DEV-15); a rule fixed in advance decided which set each test uses. GPU time: 42.5 H100-hours (336 registered runs) and 25.4 A100-hours (104 runs).

## Raw run data

`results/final/runs.csv` holds everything the analysis reads. The underlying per-run records (config, code version, validation curve, per-band accuracy) are in **`results-data-v2.tar.gz`** (7.4 MB, 124 MB unpacked) in the repository root. To unpack them:

```
shasum -a 256 -c results-data-v2.tar.gz.sha256
tar -xzf results-data-v2.tar.gz
```

This fills `results/runs/` (479 run records). The records are as written by the training runs, except that the cluster folder in their file paths was replaced with `$SCRATCH/kda/`. `scripts/collect.py` rebuilds `results/final/runs.csv` from them exactly (step 5 above).

The token-wise gate samples (DEV-3) are not included, and no reported result needs them.

## Pre-registration and deviations

- **[prereg-v1.md](prereg-v1.md)** (2026-11-01): the registered text, copied exactly from tag `prereg-v1`, below a short release note. The date comes from the authors' private development history, so it cannot be verified from this repository. The records of all 336 registered runs name the registration commit (`2c7785d`), but the authors produced those records too, so they are not independent proof. The text fixes hypotheses H1–H5, outcomes, design, the equivalence margin δ = 4.25 points, verdict rules and the pilot record, fixed before any main-grid run, with the analysis code frozen alongside (§10).
- **[prereg.md](prereg.md)**: a reworded copy. Its header lists where it differs from the registered text, which counts.
- **[DEVIATIONS.md](DEVIATIONS.md)**: every change after that, DEV-1 to DEV-19 (the tags also appear in code comments), and observations from an independent audit of the final analysis.
- The scripts in `analysis/exploratory/` were written after results had been seen; they are reported as exploratory or post hoc and change no registered verdict.

## Authors and license

Noah Kostesku, Ethan Bobrik, Tony Wang, Happy Zhou.

- **Code:** [MIT license](LICENSE).
- **Paper, figures and data:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-CC-BY-4.0.txt). This covers the paper's text and figures in `paper/`, the copies of the figures in `results/`, and the data in `results/` and `results-data-v2.tar.gz`.
- **Inter font:** its own license, [Inter-LICENSE.txt](analysis/fonts/Inter-LICENSE.txt).
