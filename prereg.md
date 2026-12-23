# Pre-registration, reworded copy: decay-gate granularity in Kimi Delta Attention

> **This is not the registered text.** It is a copy that was reworded after registration to make it easier to read.
> The registered text is in [prereg-v1.md](prereg-v1.md): below a short release note, an exact copy of the file at tag
> `prereg-v1` (2026-11-01, git blob `cab345d3e0dedebd5edea9240096441d578c76ca`). The note says why readers cannot
> verify that date from this repository. Where the two differ, `prereg-v1.md` counts.
>
> The hypotheses, tests, verdict rules, δ, α, Holm family, run grid, training settings and test-set hashes are the
> same in both. These differences affect the meaning:
>
> - **Go/no-go rule (§7).** Registered: "If 1–3 fail, the idea changes". Here: "If any of criteria 1–3 fail, the
>   research direction is reconsidered".
> - **Left out here:** that parameter counts are "not matched" (§5); that a rerun gets the suffix `_a2` and both
>   records are kept; that all 39 pilot runs were done before the tag (§7); the G = 1 per-band results of pilot
>   stage 1b; that the original design used G up to 64; and some model-fitting settings.
> - **Added here:** the remark in pilot stage 1c that G = 32 converged substantially earlier on b7. It describes one
>   seed at learning rate 1e-3 and does not hold across the pilot.
> - **Errors here:** G is called "group sizes", and pilot stage 1b lists the d_k and G values in the wrong order.
> - **§10 and §11.** The file hashes and the empty table for later changes were replaced by a pointer to
>   [DEVIATIONS.md](DEVIATIONS.md).

Registered on: 2026-11-01

This document fixes the hypotheses, outcomes, design, margins and analysis code before any
main-grid run (E1, E2, E2-ctrl, E3, uncued) starts. Every reported result can be checked against
it. It is self-contained. Where the code departs from the original design, the departure is
listed in `DEVIATIONS.md` under a `DEV-n` tag for reference. Any change made after this tag goes in
section 11.

_Notation_

- Accuracy is given in percentage points ("points") or as a proportion. Ex. δ = 4.25 points = 0.0425.
- `Gmax` is the largest G in a comparison: **32** in this study (DEV-11).
- "Seed-paired" means runs with the same seed. A given seed produces the same
training batches for every G, so runs are paired by seed.

---

## 1. Research question and objectives

**Research question:** How fine-grained should forgetting be in delta-rule linear attention?

Kimi Delta Attention (KDA) multiplies its matrix memory state by a learned, data-dependent decay
at every token. Gated DeltaNet uses one decay per head (G = 1); KDA uses one per key channel
(G = d_k). Thus, we treat G, the number of independent decay gates per head, as a controlled dial
between those endpoints. Each of the G gates is shared by d_k / G adjacent key channels. We ask
whether finer gates help because they let one sequence hold several memory timescales at once,
or only because they add capacity.

This is a controlled empirical study of an established design choice. It extends the published
endpoint-only comparisons. It does NOT propose a new architecture.

| ID | Objective | Experiment |
|---|---|---|
| O1 | Measure recall vs G on single-timescale recall: are gains capacity, or timescale coverage? | E1, E2 m = 1 |
| O2 | Test whether the optimal granularity G\* grows with the number of simultaneous timescales m | E2, E2-ctrl |
| O3 | Separate within-head granularity from head count at equal state size | E3 |
| O4 | Characterize learned timescales and test whether slow channels are causally necessary | H4 (gate statistics), H5 (ablation) |
| O5 (optional) | Check the direction of effects in small-scale language modelling | E5: **not run, not pre-registered** |

---

## 2. Hypotheses and verdict rules

The rules below are the rules implemented in `analysis/stats.R` at the frozen commit (section 10).
If the prose and the code ever disagree, the code at that commit defines the test.

General conventions (all tests):
- Unit = run. Run accuracy = macro accuracy: the unweighted mean of the run's per-band test
  accuracies.
- α = 0.05. δ = 0.0425.
- Every paired test reports the estimate (mean seed-paired difference), the 95 % t CI, and a
  paired bootstrap 95 % CI: percentile method, B = 10,000 resamples of the seed-paired
  differences, R seed 4451.
- Inputs to the paired tests (H1, G\*, H2b, H3a) are run macro accuracies. H2a uses the binary
  success outcome (section 3).

### H1: single timescale, no granularity benefit (O1). Confirmatory, 3 tests

**Hypothesis:** With one band (m = 1), G = 1 is non-inferior to Gmax: acc(G = 1) − acc(Gmax) > −δ.

**Tests:** For each band, the seed-paired differences d = acc(G = 1) − acc(G = 32), with n = 8 seeds:
- `H1_b0`: E1, band b0
- `H1_b7`: E1, band b7
- `H1_b3`: E2, m = 1 (band b3)

Non-inferiority uses a one-sided paired t-test of H0: mean(d) ≤ −δ. Its p-value enters Holm. A band
PASSES if its Holm-adjusted p < α **AND** the lower bound of the 95 % t CI of mean(d) is > −δ.

**Verdict:** Confirmed if 3 / 3 bands pass, partial if only 2 / 3 and rejected otherwise (finer gates
then help through capacity or optimization, not timescales). It's not evaluable if any band's test
cannot be run.

### G\*: optimal granularity per m. Confirmatory (this is part of the H2a verdict, and outside Holm)

**Definition:** For E2 at each m ∈ {1, 2, 4, 8}: G\*(m) is the smallest G ∈ {1, 2, 4, 8, 16}
whose seed-paired 95 % t CI of acc(G) − acc(32) lies entirely above −δ. If no G < 32 passes,
G\*(m) = 32. The test for each (m, G) is reported (`Gstar_m{m}_G{G}`).

**Uncertainty:** Seed bootstrap: resample the 8 seeds with replacement (B = 10,000, R seed 4451),
recompute G\*(m) for every m in each resample. The report gives the point G\*(m), the bootstrap
median, the 2.5 % and 97.5 % quantiles (type 1), and the bootstrap probability of each G level.

### H2a: G\* increases with m (O2). Confirmatory, 1 Holm test

**Hypothesis:** With a within-sequence mixture at H = 1, the granularity needed grows with the
number of simultaneous timescales.

**Test:** Binomial GLMM on the E2 runs (192):
- `glmer(success ~ log2G * log2m + (1 | seed), family = binomial)`. Here, p = likelihood-ratio test against the additive model
- `success ~ log2G + log2m + (1 | seed)`. CI of the interaction coefficient: profile likelihood, with
a Wald fallback if profiling fails (the fallback is labelled in the output)

The Interaction PASSES if the Holm-adjusted p < α **AND** the interaction estimate > 0 **AND** the
lower bound of its 95 % CI > 0.

The G\* pattern PASSES if the bootstrap-median G\*(m) is non-decreasing over m = 1, 2, 4, 8
**AND** the median G\*(8) > the median G\*(1).

**Verdict:** Confirmed if both pass and not confirmed otherwise. It's also not evaluable if either cannot be computed.

### H2b: between-sequence control (O2). Confirmatory, 1 Holm test

**Hypothesis:** When each sequence draws all its pairs from one band (m = 4 over the dataset, one
timescale per sequence), a data-dependent scalar gate is enough, so G = 1 is equivalent to Gmax.

**Test:** E2-ctrl, seed-paired d = acc(G = 1) − acc(G = 32), n = 8. TOST: (here, two one-sided paired
t-tests) at α (H0: mean ≤ −δ and H0: mean ≥ +δ). Also, p = the larger of the two p-values (equivalently,
the 90 % CI lies inside ±δ).

**Verdict:** Confirmed if the Holm-adjusted p < α, and not confirmed otherwise.

### H3: heads vs channels at equal state (O3). (Confirmatory, 1 Holm test (intersection–union))

- **H3a:** At equal total state (1,024 entries per layer) and equal H·G, H = 4 is equivalent to
H = 1: heads substitute for within-head granularity.
- **H3b:** H matters because it makes a difference whether the decay rates sit in separate heads or inside one head.

**Data:** E3 runs (H = 4, d_k = 16, G ∈ {1, 2, 4}, m ∈ {4, 8}) and the reused E2 cells (H = 1,
d_k = 32, G ∈ {4, 8, 16}, m ∈ {4, 8}). Matched H·G ∈ {4, 8, 16}.

**Tests:**
1. `H3_TOST_HG{4,8,16}`: at each matched H·G, the differences acc(H = 4) − acc(H = 1) are paired by
   (seed, m) and then averaged over m within seed (n = 8). TOST at ±δ as in H2b.
2. `H3` (Holm): intersection–union test. p = the maximum of the three TOST p-values
3. `H3_LRT` (outside Holm, unadjusted α): ML fits of `lmer(logit_acc ~ factor(HG) * factor(m) + (1 | seed))` and the same with `+ factor(H)`. p = LRT; both AICs are reported.

`logit_acc` = qlogis(macro acc), clamped to [ε, 1 − ε] with ε = 0.5 / (the run's total test queries).

**Verdict:** H3b is supported if the LRT p < α. Otherwise, H3a is supported if the IUT's Holm-adjusted
p < α (all three TOSTs pass). Otherwise it's inconclusive. A non-significant LRT alone is NEVER
evidence for H3a.

### H4: learned timescales cluster at the bands (O4). (Exploratory, not tested)

In the G = 32 E2 runs, take the log half-lives of every gate group in both layers. A Gaussian
mixture is fitted per run and pooled per m. The number of components k is selected by BIC. We expect k within ±1 of m, with centres near the lag bands.

Note that this is computed by `analysis/figures.py`. No p-value and no verdict.

Half-life of group j = ln 2 / (−E_t[g_{t,j}]), with g the log-decay, averaged over 256 test sequences.

### H5: slow channels are causally necessary (O4). (Confirmatory, 2 Holm tests)

**Hypothesis:** Ablating the 20 % longest-half-life gate groups lowers long-band accuracy more
than ablating a random 20 % or the shortest 20 %.

**Runs:** Eval only, on final checkpoints of the E2 runs with G ∈ {16, 32} × m ∈ {4, 8} ×
8 seeds = 32 runs. Runs that failed on NaN/Inf loss are skipped, because their weights are not usable.

**Ablation:** In each layer, k = floor(0.2 · H · G) whole groups are chosen: the longest-lived, the
shortest-lived, or a random set from `rng([3_000_000 + seed, 0])`. This gives 3 groups at G = 16 and 6 at G = 32.Both layers are ablated at once by setting those groups' log-decay to −20. The ablated model runs on the `fla_recurrent` kernel and is scored on the run's hash-checked test set.

**Tests:** These are done _per run_, the drop on its longest band (b7) = baseline acc − ablated acc.
- `H5_long_vs_random`: d = drop(long) − drop(random)
- `H5_long_vs_short`: d = drop(long) − drop(short)

Each is tested with a two-sided Wilcoxon signed-rank test of d against 0 (which is a normal approximation).
That p-value enters Holm. Each also reports the bootstrap 95 % CI of mean(d) (percentile, B = 10,000).
A comparison PASSES if the Holm-adjusted p < α **AND** mean(d) > 0 **AND** the lower bound of the bootstrap CI is > 0.

**Verdict:** Confirmed if both comparisons pass, and not confirmed otherwise.

### Multiplicity

Holm correction is done over exactly these 8 confirmatory tests: `H1_b0, H1_b7, H1_b3, H2a, H2b, H3, H5_long_vs_random, H5_long_vs_short`. The family size stays 8 even if a test cannot be run. The G\* non-inferiority tests, the individual H3 TOSTs and the H3 LRT are not in the Holm family. They feed into the H2a and H3 verdicts as described above.

---

## 3. Outcomes

### Primary: success rate (the bimodality switch)

The original primary outcome was mean test accuracy. The design pre-declared a switch to success rate
if outcomes were bimodal across seeds. The pilot was bimodal (section 7), so the switch applies.

- **Success** means the run did not fail **AND** macro test accuracy ≥ 0.90
- Success is the outcome of the H2a GLMM. Success rate is reported for every cell
- The paired tests (H1, G\*, H2b, H3a) use run macro accuracy, as their verdict rules are stated in
  accuracy points (δ)

### Secondary
- **All-bands-learned rate** means the run did not fail **AND** every band's test accuracy ≥ 0.50
- **Per-band test accuracy**, and the per-band learned rate (band accuracy ≥ 0.50), for every cell × band
- **Paired bootstrap 95 % CIs** for every paired test (section 2)
- **H2a - original model**: `lmer(logit_acc ~ log2G * log2m + (1 | seed))`, ML, with an LRT for the interaction
- **Cluster sensitivity**: the H2a GLMM refitted with a `cluster` fixed effect. This is run only if the E2 runs
  span more than one cluster. With every run on Fir (section 5) it is reported as "not run (1 cluster)"
- Descriptives for every cell: n, mean, SD, median, min, max, number failed, success rate,
  all-bands-learned rate. The uncued robustness row is reported this way (descriptive only).

### Exploratory
- **Time-to-learn (TTL)** per band: `steps_to_leave_chance_band`, the first eval step (every 100 steps)
  at which the band's validation accuracy exceeds 5/256 (chance = 1/256). A band that never leaves
  chance is right-censored at the step budget (30,000). On the E2 run × band rows: Cox models `coxph(Surv(time, learned) ~ log2G + strata(seed))`, reported as the hazard ratio per doubling of G. One model is fitted pooled over all rows, one per m, and one per band. The pooled and m > 1 models use robust `cluster(run_id)` SEs. Kaplan–Meier median steps are reported per G × m and per G × m × band (outside Holm)
- **H4** (section 2)
- Diagnostics are logged per run, with no inference: steps to 80 % validation accuracy, final training loss,
  median decay, value-only accuracy.

### Missing data and failures in the analysis
Every run is kept. A failed run (NaN/Inf loss, section 5) is never a success and never all-bands-learned.
If its test accuracy is missing, it is set to chance (1/256). The analysis uses the last attempt that
did not fail, or the last attempt if all attempts failed.

---

## 4. Tasks

**Multi-timescale recall (MTR):** Sequences of T = 1,280 tokens. Each sequence holds N key–value
pairs. A pair is written as (key, value) and queried L tokens later by repeating the key; the model
MUST output the value. Keys are unique within a sequence, so the delta rule cannot erase a pair by
overwriting it, and decay must do the forgetting. Every other position is a filler token. The loss and
accuracy are computed only at query positions. Also, accuracy = argmax over the full vocabulary.

**Vocabulary (1,313):** Note that we have pad 0, filler 1–32, keys 33–1056 (1,024), and values 1057–1312 (256).

**Bands:** There are 8 log-spaced lag bands, each half an octave wide. L ~ log-uniform within the pair's band.

| Band | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 |
|---|---|---|---|---|---|---|---|---|
| Lag (tokens) | 16–22 | 28–39 | 48–67 | 82–116 | 141–200 | 244–344 | 420–594 | 724–1024 |

**Conditions:** The total load is fixed at N = 128 pairs per sequence, split equally across the m bands, so "more bands" never means "more pairs".

| Condition | Bands | Mixture | Used in |
|---|---|---|---|
| m = 1 | b3 | within | E2 |
| m = 2 | b0, b7 | within | E2 |
| m = 4 | b0, b2, b5, b7 | within | E2, E3 |
| m = 8 | all | within | E2, E3 |
| single band | b0 or b7 | — | E1 |
| between | b0, b2, b5, b7; all N pairs of a sequence from one band, chosen uniformly | between | E2-ctrl |
| uncued | b0, b2, b5, b7 | within, `key_cue = false` | uncued row |

Write positions are sampled so that write + lag < T and no two events share a position (rejection sampling). Long-band pairs therefore write early.

**key_cue (band-cued keys) default is ON:** The 1,024 keys form 8 blocks of 128. Band b draws its
keys from 33 + 128b … 160 + 128b, so the key identifies the band. The uncued row draws keys from the full range. N = 128 is the largest load that fits a band's block at m = 1 or in the between control.

**Data streams:**
- Training batches: `np.random.default_rng([seed, step])`. There is no global RNG, so the same seed gives identical data for every G
- Validation: a fixed set of 256 sequences from `rng([1_000_000 + seed, 0])`, scored every 100 steps.
- Test: 2,000 sequences per condition from `rng(2_000_000 + condition_id)`, identical for every run. Each run regenerates its test set and refuses to score unless the SHA-256 (tokens + targets) matches the pinned hash.

**Test-set seeds and pinned hashes** (N = 128; from the file `tests/fixtures/test_set_hashes.json`).

| ID | Condition | Seed | SHA-256 |
|---|---|---|---|
| 0 | mtr_m1 (b3) | 2,000,000 | `8a7a6964cc03f584ffa8b84514dff7ea901682f3a4dbc20c6c4aef57d835df19` |
| 1 | mtr_m2 (b0, b7) | 2,000,001 | `1625aa5986088c74ebe0f31ca923da36c96d3ef08960952d52a73b2022e687d9` |
| 2 | mtr_m4 | 2,000,002 | `3195e7ddaff8cd49ceaad331ea4faf218cfccc7f23921919f3e1c78d63b837ab` |
| 3 | mtr_m8 | 2,000,003 | `b65f4ab0b271e6720d20f4c89fce06e91b930efec94bed16775798cb36d191fe` |
| 4 | mtr_b0 | 2,000,004 | `6baa43145f854ed9bd62850ad5ad0993de74a1b495ee16fd5271e11968612293` |
| 5 | mtr_b7 | 2,000,005 | `f6ff12d926ca5c0715b9891088a2a5d1893ec5b6239e4a9503fef36b96f3881f` |
| 6 | mtr_m4_between | 2,000,006 | `d6e1668d6a8b6bee8fd80a0c184feb89705964c95f22ade16873f4b985c28d36` |
| 7 | mtr_m4_uncued | 2,000,007 | `79943c16c2ceb426c163248956bbfb08118690596ef1810f7a70c2d3c31397d9` |

Condition IDs are never renumbered or reused (`src/conditions.py`). The MQAR anchor (E0) has no generator or condition ID (DEV-7).

---

## 5. Fixed design

### Model

For the model we have two pure KDA layers, each followed by a SwiGLU MLP (hidden 344). Pre-norm RMSNorm, d_model = 128, causal depthwise convs (kernel 4) on q/k/v, L2-normalized q/k, sigmoid β, and a per-head output RMSNorm over d_v. The gate dial is a low-rank projection d_model → d_k → H·G gives G raw values per head. The log-decay is g = −exp(A) · softplus(raw + b), and each of the G values is repeated d_k / G times across the key channels. The initialization is the same at every G, which has A = 0, gate bias b = −4.60 (initial decay ≈ 0.99, half-life ≈ 69 tokens), and no random per-channel bias (fla's default is overridden).

| | Headline (E1, E2, E2-ctrl, uncued) | E3 |
|---|---|---|
| Heads H | 1 | 4 |
| d_k = d_v | 32 | 16 |
| State per layer (H·d_k·d_v) | 1,024 | 1,024 |
| G levels | see the grid | 1, 2, 4 (H·G = 4, 8, 16) |

The parameters are ~0.65 M at H = 1, d_k = 32 (653k at G = 1, 655k at G = 32) and ~0.63 M in E3. Only the
gate's last layer changes with G. Exact counts are reported.

### Experiment grid

| Exp | Cells | Seeds | Runs | Tier |
|---|---|---|---|---|
| E1 single band | G ∈ {1, 8, 32} × {b0, b7}, H = 1 | 0–7 | 48 | confirmatory (H1) |
| E2 mixture (headline) | G ∈ {1, 2, 4, 8, 16, 32} × m ∈ {1, 2, 4, 8}, H = 1, within | 0–7 | 192 | confirmatory (H1 b3, G\*, H2a) |
| E2-ctrl | G ∈ {1, 4, 32}, m = 4, between | 0–7 | 24 | confirmatory (H2b) |
| E3 | H = 4, d_k = 16, G ∈ {1, 2, 4} × m ∈ {4, 8}; H = 1 cells reused from E2 | 0–7 | 48 | confirmatory (H3) |
| **Main total** | | | **312** | |
| Uncued row | G ∈ {1, 4, 32}, m = 4, key_cue = false | 0–7 | 24 | descriptive |
| H5 ablation | E2 G ∈ {16, 32} × m ∈ {4, 8} checkpoints | 0–7 | 32 (eval only) | confirmatory (H5) |
| E0 MQAR anchor | G ∈ {1, 32} × T ∈ {256, 512} | 3 | 12 | **deferred** (DEV-7) |

There are 8 seeds (0–7) for every experiment that feeds a confirmatory test. E0 would use 3 seeds; it is deferred.

### Training (identical for every run!)

| Setting | Value |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.95), weight decay 0.1 on parameters with ndim ≥ 2; none on biases, norm weights, A or the gate bias |
| Learning rate | 3e-3 for every G (the pilot LR rule), 5 % linear warm-up, cosine decay to 10 % |
| Batch | 64 sequences × 1,280 tokens |
| Step budget | 30,000 steps (DEV-13), identical for every run, no early stopping |
| Evaluation | Validation every 100 steps (fixed 256-sequence set); test set at the final step |
| Precision | bf16 autocast, recurrent state in fp32; gradient clipping 1.0 |
| Checkpoint | every 1,000 steps; a run interrupted by the time limit resumes from its last checkpoint |
| Backend | `fla_chunk` (training), `fla_recurrent` (H5 ablation) |

### Failure rule (DEV-1, DEV-2)
A run fails **ONLY** on a NaN/Inf loss. A failed run is rerun once with the same seed as attempt 2. A second failure is logged, counted in the success-rate analysis as a non-success, and never dropped. A run still at chance at the end of its budget is not a failure: it is recorded as it is. There is no early termination.

### Hardware and software
- **Fir (Alliance), full NVIDIA H100, K = 1 run per GPU** (one run per array task slot. Note that packing
  gave no throughput gain in the Fir preflight). About 430 seconds per run at H = 1 and 540 s at H = 4
- One code commit and one locked environment for every run (`requirements-gpu.lock`: torch 2.14.1,
  triton 3.6.0, fla-core 0.6.0 = flash-linear-attention tag v0.6.0, commit 413ad2c). A job fails on
  any mismatch. The GPU kernels are not bit-deterministic, so reruns match within seed noise
- Each run JSON and `runs.csv` record `gpu` and `cluster`

---

## 6. Equivalence margin δ = 4.25 points

**Rule (FIXED BEFORE THE PILOT):** δ = max(2 points, 1.25 × the pilot SD of the seed-paired difference
acc(Gmax) − acc(G = 1) at m = 4, H = 1). The 2-point floor is the practical-significance floor.
The factor 1.25 with 8 seeds gives a true zero difference an ≈ 87 % chance of passing TOST (simulated).
Test-set noise (2,000 sequences and binomial SE 0.2–0.6 points per band) is negligible next to seed noise.

Computation done on pilot stage 2, lr 3e-3 (the chosen LR), H = 1, d_k = 32, N = 128, m = 4, 30k steps.
The seed-paired macro differences acc(G = 32) − acc(G = 1) are:

| Seed | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| G = 1 | .9085 | .6454 | .9901 | .9704 |
| G = 32 | .9674 | .6569 | .9925 | .9474 |
| Difference | +.059 | +.011 | +.002 | −.023 |

We have mean +0.0125 with sample SD = 0.0342 (3.42 points). The SD was rounded to 3.4 points, so
δ = max(2, 1.25 × 3.4) = 4.25 points (0.0425). Without the rounding, the value would be 4.28.
So 4.25 is the fixed value, as one can see it is the default `--delta 0.0425` of `analysis/stats.R` at the frozen commit.

---

## 7. Pilot calibration

The pilot set N, d_k, the LR, the step budget and δ. Pilot runs are not used in any confirmatory test.
All pilot runs use m = 4 (b0, b2, b5, b7), within, key_cue on.

**Stage 1 — Load Sweep (3 runs):** Fixed `G = 1`, `H = 1`, `d_k = 64`, learning rate = `1e-3`, 10k training steps, and seed 0. Swept `N ∈ {64, 96, 128}`. Test accuracy reached 99.7–100% across all bands and values of `N`, indicating that `G = 1` was already at ceiling performance. Further increases in `N` were constrained by the cued-key implementation, which supports a maximum of `N = 128`.

The originally planned sweep, `N ∈ {16, 32, 64}`, had already been replaced by the pre-declared fallback, `N ∈ {64, 96, 128}`, following the FIR preflight: both `G = 1` and `G = 64` reached approximately 100% accuracy by step 3,000 at `N ≤ 32`.

**Stage 1b — Capacity Probe (4 runs):** Fixed `N = 128`, `H = 1`, learning rate = `1e-3`, 10k steps, and seed 0. Evaluated `d_k ∈ {16, 32}`, with corresponding group sizes `G ∈ {1, 32}` and `G ∈ {1, 16}`, respectively.

At `d_k = 32`, macro test accuracy was 66.6% for `G = 1` and 71.0% for `G = 32`. However, `G = 32` failed to learn band 7 (0.004 accuracy, effectively at chance). At `d_k = 16`, accuracy fell further to 53.4% for `G = 1` and 47.8% for `G = 16`. These results motivated the selection of `d_k = d_v = 32` as the headline configuration (DEV-11).

**Stage 1c — Step-Budget Probe (4 runs):** Fixed `d_k = 32`, `N = 128`, and learning rate = `1e-3`. Extended the training budget to 30k steps and evaluated `G ∈ {1, 32}` across seeds `{0, 1}`. Test accuracy was evaluated per band (b0/b2/b5/b7), alongside macro accuracy:

| Configuration | Seed 0 | Seed 1 |
|---|---|---|
| `G = 1` | 1.00 / 1.00 / 0.004 / 0.004 (0.50); b5 and b7 never escaped chance | 0.98 / 0.97 / 0.89 / 0.93 (0.94); b7 escaped chance at step 21,600 |
| `G = 32` | 1.00 / 1.00 / 0.004 / 0.004 (0.50); same outcome | 0.99 / 0.98 / 0.95 / 0.94 (0.97); b7 escaped chance at step 1,900 |

*Accuracy values are reported in b0/b2/b5/b7 order, with macro accuracy in parentheses.*

Outcomes were strongly bimodal across seeds: long-memory bands were either learned successfully or remained at chance. Seed 0 failed to learn b5 and b7 under both configurations, whereas seed 1 learned both, with `G = 32` converging substantially earlier on b7.

**Stage 2 — Learning Rate Grid with Multiple Seeds (24 runs):** Fixed `H = 1`, `d_k = 32`, `N = 128`, and a 30k-step training budget. Evaluated three learning rates (`LR ∈ {5e-4, 1e-3, 3e-3}`), two group sizes (`G ∈ {1, 32}`), and four random seeds (`{0, 1, 2, 3}`), yielding 24 runs in total.

Macro test accuracy was recorded independently for each seed (0, 1, 2, 3):

| LR | G | Seeds 0 / 1 / 2 / 3 | Mean | Runs with b7 ≥ 0.5 |
|---|---|---|---|---|
| 5e-4 | 1 | .242 / .731 / .858 / .844 | .669 | 2/4 |
| 5e-4 | 32 | .966 / .950 / .706 / .584 | .802 | 2/4 |
| 1e-3 | 1 | .502 / .943 / .926 / .779 | .788 | 2/4 |
| 1e-3 | 32 | .502 / .967 / .640 / .941 | .763 | 2/4 |
| 3e-3 | 1 | .909 / .645 / .990 / .970 | .879 | 3/4 |
| 3e-3 | 32 | .967 / .657 / .993 / .947 | .891 | 3/4 |

Failures were seed-paired across values of `G`. The `LR = 1e-3`, seeds 0 and 1 runs exactly reproduced the Stage 1c results. At `LR = 3e-3`, the slowest successful b7 escape occurred at step 16,800, motivating the 30k-step training budget (DEV-13). Median wall-clock time was 431 seconds per run.

- **Learning rate selection rule:** If `G = 1` and `Gmax` achieve their best results at the same learning rate, that rate is selected globally for all values of `G`. Otherwise, each `G` receives its own best learning rate from the same grid. Both configurations performed best at `LR = 3e-3`; therefore, `LR = 3e-3` was selected for all `G`.

- **δ (decision threshold):** `δ = max(2, 1.25 × 3.4) = 4.25` percentage points (Section 6).

**Stage 2b — H = 4 Cells (4 runs):** Evaluated a four-cell configuration with `H = 4`, `d_k = 16`, `N = 128`, `LR = 3e-3`, and a 30k-step training budget across seeds `{0, 1}`.

Macro test accuracy (seeds 0, 1):
- `G = 1`: 0.991 / 0.984
- `G = 16`: 0.948 / 0.973

All four runs successfully learned every band, with per-band accuracy ≥ 0.89. The slowest successful escape occurred for `G = 16`, seed 0, on b7 at step 13,600. Wall-clock time ranged from 540–545 seconds per run.

### Go/No-Go Criteria (Fixed Before the Pilot)

1. Reference-vs-FLA kernel tolerance tests pass.
2. `G = 1` at `m = 4` (`H = 1`) achieves 50–70% accuracy.
3. Seed SD ≤ 10 percentage points, or bimodality is handled through the success-rate switch.
4. `Gmax − G = 1 ≥ 5` percentage points at `m = 4`.

**Decision rule:**
- If criteria 1–3 pass but criterion 4 fails, the study proceeds under the pre-declared null framing.
- If any of criteria 1–3 fail, the research direction is reconsidered.

### Go/No-Go Record (Verbatim)

> (1) pass; (2) G1 mean 88% at 30k, above the 50–70% band, outcomes bimodal; (3) bimodality →
> pre-registered success-rate switch; (4) G32−G1 = +1.2 < 5 → the pre-declared null framing applies.

### Interpretation of the Null Framing

At `m = 4`, the pilot showed no performance gap exceeding 5 percentage points between `G = 32` and `G = 1`. Accordingly, the a priori expected outcome is the interpretation specified in Row 4 of Section 8:

> `G = 1 ≈ Gmax` across all conditions at `H = 1`.

This result will be reported as a well-powered null, supported by equivalence and non-inferiority confidence intervals (CIs).

The hypotheses and pre-registered verdict rules remain unchanged. Any positive result (e.g., H2a confirmation) will still be reported according to its corresponding decision rule. Failure to confirm H2a is the expected outcome under the null framing, not a failure of the study.

---

## 8. Pre-declared interpretations

| Outcome | Interpretation |
|---|---|
| H1, H2a, H2b confirmed | Finer gates help exactly when one sequence needs several timescales at once: the headline |
| H1 rejected (G helps at m = 1) | The gain is capacity or optimization, not timescale coverage; check the LR and diagnostics |
| H2a confirmed, H2b rejected | Scalar gating fails to adapt per sequence; the timescale account is incomplete |
| G = 1 ≈ Gmax everywhere at H = 1 | Delta-rule erasure or the two layers substitute for granularity; report as a well-powered null with equivalence CIs |
| H3a supported | Heads substitute for channels; practical rule H·G ≥ m |
| H5 confirmed / H4 ≈ m clusters | Mechanistic support: slow channels carry long-lag memory |
| E5 shows no difference | Expected at this scale; do not over-interpret (E5 is not run) |

Theory note: with H = 1, each of the two layers has its own gate, so even G = 1 gives two decay rates.
The predicted G\* therefore ranges from ceil(m/2) to m (effective heads 1–2), not exactly m.

---

## 9. Deviations before pre-registration

All deviations are documented in `DEVIATIONS.md` (planned / implemented / why) and tagged in the code.

| ID | Subject |
|---|---|
| DEV-1 | Failure = NaN/Inf loss only, one rerun. No chance-at-25 % rule. time-to-learn recorded |
| DEV-2 | Attempt suffix `_a{n}` on run names |
| DEV-3 | Token-wise gate samples stored outside git |
| DEV-4 | CPU smoke budget 2,000 steps |
| DEV-5 | Fixed 256-sequence validation set per run |
| DEV-6 | Smoke short band at lags 10–14 |
| DEV-7 | E0 (MQAR) deferred; main grid 312 runs |
| DEV-8 | Extra `runs.csv` columns |
| DEV-9 | Gradient tolerance checked on `fla_chunk` only, and H5 on `fla_recurrent` |
| DEV-10 | Multi-cluster policy (H100 only, assigned by seed, cluster recorded, cluster sensitivity) |
| DEV-11 | Headline d_k = d_v = 32, Gmax = 32, N = 128; E3 at H = 4, d_k = 16 |
| DEV-12 | Scale-aware forward tolerance in the kernel tests |
| DEV-13 | 30,000-step budget instead of ~50k |

`DEVIATIONS.md` also lists the design choices that the original design left open (weight decay,
layer details, accuracy definition, condition registry, band-cued keys, gate-initialization test,
software pins, pilot stages, H5 selection).

---

## 10. Analysis Code and Reproducibility

The analysis is frozen at commit **`836770f1a18305b62e6f0c4bf4de70229b950253`** (the final polish commit). Subsequent commits update `prereg.md` but do not modify any analysis files.

At the frozen commit, the analysis files have the following Git blob SHA-1 hashes:

| File | Git blob SHA-1 |
|---|---|
| `analysis/stats.R` | `87c2fbe091fb995e6254959aca77379645e0bd98` |
| `analysis/figures.py` | `79c4191dd3d250b8c77756b851567381ac6127c5` |

Verify the file hashes with:

```bash
git hash-object analysis/stats.R analysis/figures.py
```

The command must return the two hashes listed above for the reported results to be reproducible.

**Execution:** Run the analysis using the following fixed commands and arguments:

```bash
python analysis/reproduce.py
# Runs stats.R, followed by figures.py, on:
# results/runs.csv, results/ablation.csv, results/gates/

Rscript analysis/stats.R --delta 0.0425 --alpha 0.05 --boot 10000
# Uses the documented default arguments.
```

**Validation:** The analysis pipeline was executed end to end on mock data conforming to the exact `runs.csv` schema, using both scenarios (`--scenario effect` and `--scenario null`) via `analysis/mock_runs.py`, with validation through `tests/test_analysis.py`.

**Generated outputs:**

- `analysis/out/results.json` — hypothesis verdicts, every test with its tier and Holm-adjustment flag, `G*`, time-to-learn results, and R/package versions.
- `analysis/out/tables/` — generated CSV files:
  - `tests.csv`
  - `verdicts.csv`
  - `gstar.csv`
  - `descriptives_cells.csv`
  - `descriptives_bands.csv`
  - `h5_drops.csv`
  - `time_to_learn_median.csv`
  - `runs_derived.csv`
- `analysis/out/figures/` — generated figures, including `h4_gmm.json`.

**How to check a result:** For each hypothesis, locate its row in `tables/verdicts.csv`, then find the corresponding rows in `tables/tests.csv` using the hypothesis IDs specified in Section 2.

The relevant columns are:

| Column | Meaning |
|---|---|
| `p` | Raw p-value |
| `p_holm` | Holm-adjusted p-value |
| `ci_lo` / `ci_hi` | 95% t or profile confidence interval |
| `ci_boot_lo` / `ci_boot_hi` | Bootstrap confidence interval |

Apply the corresponding pre-registered decision rule in Section 2 to determine the hypothesis verdict.

---

## 11. Deviations after pre-registration

Every change made after registration (2026-11-01) to the design, the analysis code, the margins or the outcomes is logged in `DEVIATIONS.md` (DEV-1 to DEV-19, plus observations from an independent audit). None changes δ, α, the Holm family or a verdict rule.

The files in this release differ from the registered versions in §10 only through the logged changes: `git hash-object analysis/stats.R analysis/figures.py` prints `044549caebb1e53938ca826eae747b42df307fd3` and `8dbb2d4ce198f40c829032d05ad0ae669098d773`.
