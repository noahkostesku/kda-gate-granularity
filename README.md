# kda-gate-granularity

How fine-grained should forgetting be in delta-rule linear attention?

Kimi Delta Attention (KDA) keeps a matrix memory and lets it fade at a learned rate. KDA learns
one fade rate ("decay gate") per key channel; Gated DeltaNet learns one per head. This study
treats **G, the number of independent decay gates per head**, as a dial between those two designs
(G = 1, 2, 4, 8, 16, 32 at a key width of 32) and asks whether finer gates help because one
sequence needs several memory timescales at once, or only because they add capacity.

The test bed is small and fully controlled: 2-layer models with about 0.65 M parameters, trained
from scratch on a synthetic recall task in which key–value pairs must be remembered over lags
from 16 to 1,024 tokens. Hypotheses, outcomes, margins and the analysis code were fixed in a
[pre-registration](prereg.md) before the main runs. The final analysis covers 479 runs.

CS4451, Western University, fall 2026.

## Results in one paragraph

Finer decay gates did not help in this setting. With a single lag band, one gate per head was at
least as good as 32 (**H1 confirmed**), and on the longest band it was much better (94 % against
46.5 % accuracy). The predicted benefit of finer gates when several lag bands are mixed in one
sequence did not appear: the G × bands interaction is near zero (**H2a not confirmed**, p = 0.97).
In the control where each sequence uses one band, G = 1 and G = 32 differ by about 1 point, but
equivalence could not be shown because runs vary far more from seed to seed than the pilot
suggested (**H2b not confirmed**; the test is underpowered, see
[DEVIATIONS.md](DEVIATIONS.md), Observations (e)). Four heads beat one head at the same number of
decay rates per layer, by 7 to 15 points (**H3b supported**: heads matter; the 4-head models also
have twice the key and value width). Switching off the 20 % longest-lived gate groups costs 43
points on the longest band, against 30 for a random 20 % and 20 for the shortest-lived
(**H5 confirmed**): the long-lived gates do carry the long-range memory. H4 (do the learned
half-lives cluster at the lag bands?) is exploratory. Every number is in
[results/final/](results/final/); the verdicts are in
[`analysis/tables/verdicts.csv`](results/final/analysis/tables/verdicts.csv).

## Repo map

```
src/              the model and training code (runs on CPU or GPU)
  model.py          GranularKDA (the KDA layer with G gates per head) and TinyLM
  reference.py      the KDA recurrence in plain PyTorch: CPU backend and ground truth for the GPU kernels
  tasks.py          the multi-timescale recall task; fixed test sets with SHA-256 hashes
  conditions.py     the registry of task conditions (IDs fix the test-set seeds)
  data.py           training batches that depend only on (seed, step)
  evaluate.py       accuracy per lag band; the hash-checked test set
  gates.py          gate statistics, half-lives, the H5 ablation
  train.py          config handling, the training loop, run JSON, checkpoints
configs/          base.yaml (the headline settings) and exp/<experiment>.yaml (the grids)
scripts/          making and collecting the runs
  make_grid.py, make_rerun_manifest.py                         run manifests
  cluster.sh, make_env.sh, setup_cluster.sh, gpu_preflight.sh, submit_array.sh,
  submit_ablation.sh, sync_results.sh, preflight_report.py     SLURM jobs on the Alliance clusters
  collect.py, run_ablation.py                                  run JSONs -> CSVs; the H5 ablation
  dev15_cutoff.py                                              the DEV-15 cutoff record
  make_test_set_hashes.py, make_data_package.sh                pinned hashes; the raw-data archive
analysis/         everything after the runs
  reproduce.py      one command that rebuilds all reported outputs (see below)
  stats.R           every test and verdict (frozen, prereg.md §10)
  figures.py        the planned figures (frozen, prereg.md §10)
  paper_numbers.py  numbers.tex: every number the paper prints, as LaTeX macros
  method_figures.py the paper's two schematic figures
  mock_runs.py      mock data in the real schema, for testing the analysis
  exploratory/      post hoc scripts, not pre-registered: diagnostics.py, kernel_range_check.py
tests/            pytest suite; fixtures/ pins the test-set hashes and the model's parameter layout
results/
  final/            the inputs and outputs of the final analysis (committed)
    runs.csv, ablation.csv     one row per run x band; the H5 ablation
    analysis/                  results.json, tables/, figures/, h4_gmm.json
    exploratory/               post hoc diagnostics and the kernel-range check
    *.log                      what each step printed
  gates/<cluster>/  the gate summary of every run (.npz, committed)
  pilot/            the pilot's manifests and runs.csv
  manifest.csv, manifest_uncued.csv, manifest_rescue.csv   the run manifests: main grid (312 runs),
                                                           uncued row (24), A100 rescue grid (104)
  dev15_cutoff.json, dev15_listing_*.txt, manifest_tail_h100.csv, manifest_rescue_s6s7.csv
                                                           records behind DEV-14 and DEV-15
prereg.md         the pre-registration (tag prereg-v1) and the log of later changes (§11)
DEVIATIONS.md     every departure from the original design (DEV-n), with reasons
```

The per-run JSONs (124 MB) are not in git; see [Raw run data](#raw-run-data).

Tags and commit hashes cited here refer to the development repository; its full history is
available from the authors on request.

## Reproduce the analysis (laptop, minutes)

You need Python 3.11 and R ≥ 4 with four CRAN packages. No GPU.

```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-cpu.txt -r requirements-analysis.txt
Rscript -e 'install.packages(c("lme4", "survival", "boot", "jsonlite"), repos = "https://cloud.r-project.org")'

python analysis/reproduce.py
```

`reproduce.py` reads `results/final/runs.csv`, `results/final/ablation.csv`, `results/gates/` and
`results/dev15_cutoff.json`, and runs four steps: `stats.R` (every test, table and verdict),
`figures.py`, the exploratory diagnostics, and `paper_numbers.py` (`numbers.tex`). It takes well
under a minute after the packages are installed. Outputs go to `analysis/out/`, laid out like
`results/final/`. The diagnostics step needs the [raw run data](#raw-run-data) and is skipped with
a message without it; everything else runs from a plain clone.

To check a reproduction against the committed outputs, rebuild them in place:

```
python analysis/reproduce.py --out results/final
git status --short results/final
```

With the software versions recorded in `results/final/analysis/results.json` (R 4.3.2, lme4 2.0.1)
every table, JSON, log and PNG is byte-identical, so `git status` lists only the six figure PDFs,
which embed their creation date. Other versions of R, matplotlib or scikit-learn can change last
digits or rendering.

How to read the outputs: for each hypothesis, find its row in
`analysis/tables/verdicts.csv`, then its tests in `analysis/tables/tests.csv`; the rules are in
[prereg.md](prereg.md) §2.

`reproduce.py` leaves two things out:

- **The kernel-range check** (`results/final/exploratory/kernel_range_check.csv`). It re-scores 11
  runs on the CPU reference recurrence, so it needs their final checkpoints, which are not part of
  the release, and CPU-hours:
  `python analysis/exploratory/kernel_range_check.py --ckpt-dir <folder with the .pt files>`.
- **The paper's two method schematics** (`gate_dial.pdf`, `task.pdf`). They come from
  `analysis/method_figures.py`, which draws them from the configs and uses no run data:
  `python analysis/method_figures.py --out <folder>`.

**Tests.** `pytest -q` runs the suite on CPU in a few minutes. The GPU kernel tests skip without
CUDA and fla; the analysis tests skip without Rscript.

## Retrain (GPU, SLURM)

**Try it on a laptop first (CPU, about 5 minutes).**

```
pip install -r requirements-cpu.txt
python src/train.py --config configs/exp/cpu_smoke.yaml
```

This trains a tiny model on two short lag bands for 2,000 steps; it passes if both bands reach
more than 20 % test accuracy. It writes `results/runs/<run>.json`, `results/gates/<run>.npz` and
`checkpoints/<run>.pt`. Any setting can be overridden:
`python src/train.py --config configs/base.yaml --set train.steps=20`.

**One run of the study** needs an NVIDIA GPU with the GPU environment
(`requirements-gpu.txt`; the exact versions are in `requirements-gpu.lock`) and takes about 8
minutes on an H100:

```
python src/train.py --config configs/exp/e2.yaml \
    --set task.band_ids=[0,2,5,7] model.G=1 run.seed=0 model.backend=fla_chunk
```

Compare the result with that run's rows in `results/final/runs.csv`. On the same GPU model and
locked environment our reruns were bit-identical; across GPU models expect agreement within seed
noise only.

**The full grid** ran as SLURM job arrays on the Digital Research Alliance of Canada clusters:
Fir and Nibi (H100) and Narval (A100). The scripts are specific to those clusters (module names
and paths in `scripts/cluster.sh`) and are kept as the record of how the runs were made.

Two environment variables say who is running the jobs. Neither has a default.

| Variable | Needed? | What it does |
|---|---|---|
| `ACCOUNT` | required | The Slurm account the jobs are billed to, e.g. `def-<pi>`. Every cluster script stops with a message if it is unset. It also names the project folder `~/projects/$ACCOUNT/$USER`, where the fla-core wheel and the checkpoint archive go. |
| `MAIL_USER` | optional | An address that gets one mail when a job ends or fails. Unset means no mail. |

```
export ACCOUNT=def-<pi>
export MAIL_USER=you@example.org    # optional
```

`submit_array.sh` reads both by itself. The two scripts that are submitted with `sbatch` directly
(`gpu_preflight.sh`, `submit_ablation.sh`) take the account on the command line as
`--account=$ACCOUNT`, and the job reads `ACCOUNT` from the environment it was submitted from. For
mail from those two, put `${MAIL_USER:+--mail-user=$MAIL_USER --mail-type=END,FAIL}` after
`sbatch` (bash); it expands to nothing when `MAIL_USER` is unset.

1. **Once per cluster** (login node): `bash scripts/setup_cluster.sh` fetches the pinned fla-core
   wheel and test-installs the environment. Every job then builds its environment on node-local
   disk from `requirements-gpu.lock` and stops if the GPU type or the git commit is not the
   expected one.
2. **GPU kernel tests**: `sbatch --account=$ACCOUNT --time=00:30:00 --export=ALL,TESTS_ONLY=1
   scripts/gpu_preflight.sh` compares the fla kernels with the reference recurrence.
3. **Manifests** (laptop), one row per run: `python scripts/make_grid.py main` writes
   `results/manifest.csv` (312 runs: E1, E2, E2-ctrl, E3), `make_grid.py uncued` writes
   `results/manifest_uncued.csv` (24 runs) and `make_grid.py rescue` writes
   `results/manifest_rescue.csv` (104 runs, the A100 rescue grid). All three are committed and are
   byte-identical to what the code generates at `prereg-v1` (main, uncued) and `rescue-v1`
   (rescue). `make_grid.py pilot --stage <s>` writes the pilot stages (`results/pilot/`).
4. **Submit** each manifest (cluster, clean tree at the commit to run):
   `MANIFEST=results/manifest.csv scripts/submit_array.sh`. Tasks skip finished runs, resume from
   checkpoints and requeue themselves. The script header lists the settings.
5. **Collect** (laptop): `CLUSTERS="fir nibi narval" scripts/sync_results.sh` pulls the run JSONs
   and gate summaries; `python scripts/collect.py --runs results/runs/fir results/runs/nibi
   results/runs/narval --out results/final/runs.csv` writes `runs.csv`.
6. **H5 ablation** (evaluation only, from the final checkpoints): submit
   `scripts/submit_ablation.sh` (the command is in its header), then
   `python scripts/run_ablation.py merge results/ablation/<cluster>.csv --out
   results/final/ablation.csv`.

Which runs ran where: the main grid ran on Fir (H100). 52 runs that stalled in the Fir queue (all
of E3, and E2-ctrl G = 32 seeds 4–7) were rerun on Narval A100 as separate experiments (DEV-14,
tag `rescue-v1`) and later also completed on Nibi H100 as registered (DEV-15). GPU time: 42.5
H100-hours for the 336 registered runs and 25.4 A100-hours for the 104 rescue runs.
[DEVIATIONS.md](DEVIATIONS.md) has the details and the rule that decided which set each test uses.

## Raw run data

`results/final/runs.csv` holds everything the registered analysis reads. The files behind it, one
JSON per run with its config, code version, validation curve every 100 steps and per-band test
accuracy, are packaged in one archive:

> **results-data-v1.tar.gz** (8.1 MB) is included with the project submission, with its SHA-256
> in `results-data-v1.tar.gz.sha256`.

It contains `results/runs/<cluster>/*.json` (479 runs) and `results/gates/<cluster>/*.npz` (the
gate summaries, which are also committed). Put both files in the repo root (the folder that holds
this README), then check the archive and extract it there; the files go to `results/runs/` and
`results/gates/`:

```
shasum -a 256 -c results-data-v1.tar.gz.sha256
tar -xzf results-data-v1.tar.gz
```

The exploratory diagnostics and `scripts/collect.py` then work as above.
`scripts/make_data_package.sh` builds the archive. Model checkpoints are not part of it.

## Pre-registration and deviations

- **[prereg.md](prereg.md)**, git tag `prereg-v1`, dated 2026-11-01: the hypotheses (H1–H5),
  outcomes, the fixed design, the equivalence margin δ = 4.25 points, the verdict rules and the
  pilot record, fixed before any main-grid run. The analysis code (`analysis/stats.R`,
  `analysis/figures.py`) was frozen with it (§10).
- **[prereg.md](prereg.md) §11** logs every change made after the tag, with its date and reason and
  the results it affects.
- **[DEVIATIONS.md](DEVIATIONS.md)** has the full text of every departure from the original
  design (`DEV-1` to `DEV-18`; the tags also appear in code comments) and the observations
  recorded after an audit of the final analysis.
- Tags: `prereg-v1` (registration), `rescue-v1` (code of the A100 rescue runs), `results-v1` (the
  final analysis).

The exploratory scripts in `analysis/exploratory/` were written after results had been seen. They
have no test and no verdict and are reported as exploratory.

## Authors

Noah Kostesku, Ethan Bobrik, Happy Zhou, Tony Wang.

## License

MIT, see [LICENSE](LICENSE).
