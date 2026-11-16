# Pre-registration: decay-gate granularity in Kimi Delta Attention

Tag: `prereg-v1`. Date: 2026-11-01. CS4451, Western University, fall 2026.

This document fixes the hypotheses, outcomes, design, margins and analysis code before any
main-grid run (E1, E2, E2-ctrl, E3, uncued) starts. Every reported result can be checked against
it. It is self-contained. Where the code departs from the original design, the departure is
listed in `DEVIATIONS.md` under a `DEV-n` tag (section 9). Any change made after this tag goes in
section 11.

Notation. Accuracy is given in percentage points ("points") or as a proportion. δ = 4.25 points =
0.0425. `Gmax` is the largest G in a comparison: **32** in this study (DEV-11; the original
design used 64). "Seed-paired" means runs with the same seed. A given seed produces the same
training batches for every G, so runs are paired by seed.

---

## 1. Research question and objectives

**Research question.** How fine-grained should forgetting be in delta-rule linear attention?

Kimi Delta Attention (KDA) multiplies its matrix memory state by a learned, data-dependent decay
at every token. Gated DeltaNet uses one decay per head (G = 1); KDA uses one per key channel
(G = d_k). We treat **G, the number of independent decay gates per head**, as a controlled dial
between those endpoints. Each of the G gates is shared by d_k / G adjacent key channels. We ask
whether finer gates help because they let one sequence hold several memory timescales at once,
or only because they add capacity.

This is a controlled empirical study of an established design choice. It extends the published
endpoint-only comparisons. It does not propose a new architecture.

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
- Unit = run. Run accuracy = **macro accuracy**: the unweighted mean of the run's per-band test
  accuracies.
- α = 0.05. δ = 0.0425.
- Every paired test reports the estimate (mean seed-paired difference), the 95 % t CI, and a
  **paired bootstrap 95 % CI**: percentile method, B = 10,000 resamples of the seed-paired
  differences, R seed 4451.
- Inputs to the paired tests (H1, G\*, H2b, H3a) are run macro accuracies. H2a uses the binary
  success outcome (section 3).

### H1: single timescale, no granularity benefit (O1). Confirmatory, 3 tests.
**Hypothesis.** With one band (m = 1), G = 1 is non-inferior to Gmax: acc(G = 1) − acc(Gmax) > −δ.

**Tests.** For each band, the seed-paired differences d = acc(G = 1) − acc(G = 32), with n = 8 seeds:
- `H1_b0`: E1, band b0
- `H1_b7`: E1, band b7
- `H1_b3`: E2, m = 1 (band b3)

Non-inferiority uses a one-sided paired t-test of H0: mean(d) ≤ −δ. Its p-value enters Holm. A band
**passes** if its Holm-adjusted p < α **and** the lower bound of the 95 % t CI of mean(d) is > −δ.

**Verdict.** Confirmed if 3 of 3 bands pass. Partial if 2 of 3. Rejected otherwise (finer gates
then help through capacity or optimization, not timescales). Not evaluable if any band's test
cannot be run.

### G\*: optimal granularity per m. Confirmatory (part of the H2a verdict, outside Holm).
**Definition.** For E2 at each m ∈ {1, 2, 4, 8}: G\*(m) is the **smallest** G ∈ {1, 2, 4, 8, 16}
whose seed-paired 95 % t CI of acc(G) − acc(32) lies entirely above −δ. If no G < 32 passes,
G\*(m) = 32. The test for each (m, G) is reported (`Gstar_m{m}_G{G}`).

**Uncertainty.** Seed bootstrap: resample the 8 seeds with replacement (B = 10,000, R seed 4451),
recompute G\*(m) for every m in each resample. The report gives the point G\*(m), the bootstrap
median, the 2.5 % and 97.5 % quantiles (type 1), and the bootstrap probability of each G level.

### H2a: G\* increases with m (O2). Confirmatory, 1 Holm test.
**Hypothesis.** With a within-sequence mixture at H = 1, the granularity needed grows with the
number of simultaneous timescales.

**Test.** Binomial GLMM on the E2 runs (192):
`glmer(success ~ log2G * log2m + (1 | seed), family = binomial)` (lme4, bobyqa optimizer,
maxfun 2·10⁵). p = likelihood-ratio test against the additive model
`success ~ log2G + log2m + (1 | seed)`. CI of the interaction coefficient: profile likelihood, with
a Wald fallback if profiling fails (the fallback is labelled in the output).

**Interaction passes** if the Holm-adjusted p < α **and** the interaction estimate > 0 **and** the
lower bound of its 95 % CI > 0.

**G\* pattern passes** if the bootstrap-median G\*(m) is non-decreasing over m = 1, 2, 4, 8
**and** the median G\*(8) > the median G\*(1).

**Verdict.** Confirmed if both pass. Not confirmed otherwise. Not evaluable if either cannot be computed.

### H2b: between-sequence control (O2). Confirmatory, 1 Holm test.
**Hypothesis.** When each sequence draws all its pairs from one band (m = 4 over the dataset, one
timescale per sequence), a data-dependent scalar gate is enough, so G = 1 is equivalent to Gmax.

**Test.** E2-ctrl, seed-paired d = acc(G = 1) − acc(G = 32), n = 8. TOST: two one-sided paired
t-tests at α (H0: mean ≤ −δ and H0: mean ≥ +δ). p = the larger of the two p-values (equivalently,
the 90 % CI lies inside ±δ).

**Verdict.** Confirmed if the Holm-adjusted p < α. Not confirmed otherwise.

### H3: heads vs channels at equal state (O3). Confirmatory, 1 Holm test (intersection–union).
**H3a.** At equal total state (1,024 entries per layer) and equal H·G, H = 4 is equivalent to
H = 1: heads substitute for within-head granularity.
**H3b.** H matters: it makes a difference whether the decay rates sit in separate heads or inside one head.

**Data.** E3 runs (H = 4, d_k = 16, G ∈ {1, 2, 4}, m ∈ {4, 8}) and the reused E2 cells (H = 1,
d_k = 32, G ∈ {4, 8, 16}, m ∈ {4, 8}). Matched H·G ∈ {4, 8, 16}.

**Tests.**
1. `H3_TOST_HG{4,8,16}`: at each matched H·G, the differences acc(H = 4) − acc(H = 1) are paired by
   (seed, m) and then averaged over m within seed (n = 8). TOST at ±δ as in H2b.
2. `H3` (Holm): intersection–union test. p = the maximum of the three TOST p-values.
3. `H3_LRT` (outside Holm, unadjusted α): ML fits of
   `lmer(logit_acc ~ factor(HG) * factor(m) + (1 | seed))` and the same with `+ factor(H)`.
   p = LRT; both AICs are reported.

`logit_acc` = qlogis(macro acc), clamped to [ε, 1 − ε] with ε = 0.5 / (the run's total test queries).

**Verdict.** H3b supported if the LRT p < α. Otherwise, H3a supported if the IUT's Holm-adjusted
p < α (all three TOSTs pass). Otherwise inconclusive. A non-significant LRT alone is never
evidence for H3a.

### H4: learned timescales cluster at the bands (O4). Exploratory, not tested.
In the G = 32 E2 runs, take the log half-lives of every gate group in both layers. A Gaussian
mixture (scikit-learn `GaussianMixture`, k = 1…10) is fitted per run and pooled per m. The number of
components k is selected by BIC. Expected: k within ±1 of m, with centres near the lag bands.
Computed by `analysis/figures.py` (`h4_gmm.json`, figure `h4_half_lives`). No p-value and no verdict.

Half-life of group j = ln 2 / (−E_t[g_{t,j}]), with g the log-decay, averaged over 256 test sequences.

### H5: slow channels are causally necessary (O4). Confirmatory, 2 Holm tests.
**Hypothesis.** Ablating the 20 % longest-half-life gate groups lowers long-band accuracy more
than ablating a random 20 % or the shortest 20 %.

**Runs.** Evaluation only, on final checkpoints of the E2 runs with G ∈ {16, 32} × m ∈ {4, 8} ×
8 seeds = 32 runs. Runs that failed on NaN/Inf loss are skipped, because their weights are not usable.

**Ablation.** In each layer, k = floor(0.2 · H · G) whole groups are chosen: the longest-lived, the
shortest-lived, or a random set from `rng([3_000_000 + seed, 0])`. This gives 3 groups at G = 16 and 6 at G = 32.
Both layers are ablated at once by setting those groups' log-decay to −20. The ablated model runs
on the `fla_recurrent` kernel and is scored on the run's hash-checked test set.

**Tests.** Per run, the drop on its longest band (b7) = baseline acc − ablated acc.
- `H5_long_vs_random`: d = drop(long) − drop(random)
- `H5_long_vs_short`: d = drop(long) − drop(short)

Each is tested with a two-sided Wilcoxon signed-rank test of d against 0 (normal approximation).
That p-value enters Holm. Each also reports the bootstrap 95 % CI of mean(d) (percentile, B = 10,000).
A comparison **passes** if the Holm-adjusted p < α **and** mean(d) > 0 **and** the lower bound of the bootstrap CI is > 0.

**Verdict.** Confirmed if both comparisons pass. Not confirmed otherwise.

### Multiplicity
Holm correction (`p.adjust(method = "holm", n = 8)`) over exactly these 8 confirmatory tests:
`H1_b0, H1_b7, H1_b3, H2a, H2b, H3, H5_long_vs_random, H5_long_vs_short`. The family size stays 8
even if a test cannot be run. The G\* non-inferiority tests, the individual H3 TOSTs and the H3 LRT
are not in the Holm family. They feed into the H2a and H3 verdicts as described above.

---

## 3. Outcomes

### Primary: success rate (the bimodality switch)
The original primary outcome was mean test accuracy. The design pre-declared a switch to success rate
if outcomes were bimodal across seeds. The pilot was bimodal (section 7), so the switch applies.

- **Success** = the run did not fail **and** macro test accuracy ≥ 0.90.
- Success is the outcome of the H2a GLMM. Success rate is reported for every cell.
- The paired tests (H1, G\*, H2b, H3a) use run macro accuracy, as their verdict rules are stated in
  accuracy points (δ).

### Secondary
- **All-bands-learned rate**: the run did not fail **and** every band's test accuracy ≥ 0.50.
- **Per-band test accuracy**, and the per-band learned rate (band accuracy ≥ 0.50), for every cell × band.
- **Paired bootstrap 95 % CIs** for every paired test (section 2).
- **H2a, original model**: `lmer(logit_acc ~ log2G * log2m + (1 | seed))`, ML, with an LRT for the interaction.
- **Cluster sensitivity**: the H2a GLMM refitted with a `cluster` fixed effect. This is run only if the E2 runs
  span more than one cluster. With every run on Fir (section 5) it is reported as "not run (1 cluster)".
- Descriptives for every cell: n, mean, SD, median, min, max, number failed, success rate,
  all-bands-learned rate. The uncued robustness row is reported this way (descriptive only, no test).

### Exploratory
- **Time-to-learn** per band: `steps_to_leave_chance_band`, the first eval step (every 100 steps)
  at which the band's validation accuracy exceeds 5/256 (chance = 1/256). A band that never leaves
  chance is **right-censored at the step budget (30,000)**. On the E2 run × band rows:
  Cox models `coxph(Surv(time, learned) ~ log2G + strata(seed))`, reported as the hazard ratio per doubling of G.
  One model is fitted pooled over all rows, one per m, and one per band. The pooled and m > 1 models use robust
  `cluster(run_id)` SEs. Kaplan–Meier median steps are reported per G × m and per G × m × band. Outside Holm.
- **H4** (section 2).
- Diagnostics logged per run, with no inference: steps to 80 % validation accuracy, final training loss,
  median decay, value-only accuracy.

### Missing data and failures in the analysis
Every run is kept. A failed run (NaN/Inf loss, section 5) is never a success and never all-bands-learned.
If its test accuracy is missing, it is set to chance (1/256). The analysis uses the last attempt that
did not fail, or the last attempt if all attempts failed.

---

## 4. Tasks

**Multi-timescale recall (MTR).** Sequences of T = 1,280 tokens. Each sequence holds N key–value
pairs. A pair is written as (key, value) and queried L tokens later by repeating the key; the model
must output the value. Keys are unique within a sequence, so the delta rule cannot erase a pair by
overwriting it, and decay must do the forgetting. Every other position is a filler token. Loss and
accuracy are computed only at query positions. Accuracy = argmax over the full vocabulary.

**Vocabulary (1,313).** pad 0; filler 1–32; keys 33–1056 (1,024); values 1057–1312 (256).

**Bands.** There are 8 log-spaced lag bands, each half an octave wide. L ~ log-uniform within the pair's band.

| Band | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 |
|---|---|---|---|---|---|---|---|---|
| Lag (tokens) | 16–22 | 28–39 | 48–67 | 82–116 | 141–200 | 244–344 | 420–594 | 724–1024 |

**Conditions.** The total load is fixed at N = 128 pairs per sequence, split equally across the m bands,
so "more bands" never means "more pairs".

| Condition | Bands | Mixture | Used in |
|---|---|---|---|
| m = 1 | b3 | within | E2 |
| m = 2 | b0, b7 | within | E2 |
| m = 4 | b0, b2, b5, b7 | within | E2, E3 |
| m = 8 | all | within | E2, E3 |
| single band | b0 or b7 | — | E1 |
| between | b0, b2, b5, b7; all N pairs of a sequence from one band, chosen uniformly | between | E2-ctrl |
| uncued | b0, b2, b5, b7 | within, `key_cue = false` | uncued row |

**Placement.** Write positions are sampled so that write + lag < T and no two events share a position
(rejection sampling). Long-band pairs therefore write early.

**key_cue (band-cued keys), default on.** The 1,024 keys form 8 blocks of 128. Band b draws its
keys from 33 + 128b … 160 + 128b, so the key identifies the band. The uncued row draws keys from the
full range. N = 128 is the largest load that fits a band's block at m = 1 or in the between control.

**Data streams.**
- Training batches: `np.random.default_rng([seed, step])`. There is no global RNG, so the same seed
  gives identical data for every G.
- Validation: a fixed set of 256 sequences from `rng([1_000_000 + seed, 0])`, scored every 100 steps.
- Test: 2,000 sequences per condition from `rng(2_000_000 + condition_id)`, identical for every run.
  Each run regenerates its test set and refuses to score unless the SHA-256 (tokens + targets) matches the pinned hash.

**Test-set seeds and pinned hashes** (N = 128; from `tests/fixtures/test_set_hashes.json`).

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

Condition IDs are never renumbered or reused (`src/conditions.py`). The MQAR anchor (E0) has no generator
or condition ID (DEV-7).

---

## 5. Fixed design

### Model
Two pure KDA layers, each followed by a SwiGLU MLP (hidden 344). Pre-norm RMSNorm, d_model = 128,
causal depthwise convs (kernel 4) on q/k/v, L2-normalized q/k, sigmoid β, and a per-head output RMSNorm
over d_v. The gate dial: a low-rank projection d_model → d_k → H·G gives G raw values per head.
The log-decay is g = −exp(A) · softplus(raw + b), and each of the G values is repeated d_k / G times
across the key channels. The initialization is the same at every G: A = 0, gate bias b = −4.60
(initial decay ≈ 0.99, half-life ≈ 69 tokens), and no random per-channel bias (fla's default is overridden).

| | Headline (E1, E2, E2-ctrl, uncued) | E3 |
|---|---|---|
| Heads H | 1 | 4 |
| d_k = d_v | 32 | 16 |
| State per layer (H·d_k·d_v) | 1,024 | 1,024 |
| G levels | see the grid | 1, 2, 4 (H·G = 4, 8, 16) |

Parameters: ~0.65 M at H = 1, d_k = 32 (653k at G = 1, 655k at G = 32) and ~0.63 M in E3. Only the
gate's last layer changes with G; exact counts are reported, not matched.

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

### Training (identical for every run)

| Setting | Value |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.95), weight decay 0.1 on parameters with ndim ≥ 2; none on biases, norm weights, A or the gate bias |
| Learning rate | **3e-3 for every G** (the pilot LR rule), 5 % linear warm-up, cosine decay to 10 % |
| Batch | 64 sequences × 1,280 tokens |
| Step budget | **30,000 steps** (DEV-13), identical for every run, no early stopping |
| Evaluation | Validation every **100** steps (fixed 256-sequence set); test set at the final step |
| Precision | bf16 autocast, recurrent state in fp32; gradient clipping 1.0 |
| Checkpoint | every 1,000 steps; a run interrupted by the time limit resumes from its last checkpoint |
| Backend | `fla_chunk` (training), `fla_recurrent` (H5 ablation) |

### Failure rule (DEV-1, DEV-2)
A run fails **only** on a NaN/Inf loss. A failed run is rerun once with the same seed as attempt 2
(the run name gets the suffix `_a2`, and both JSONs are kept). A second failure is logged, counted in the
success-rate analysis as a non-success, and never dropped. A run still at chance at the end of
its budget is not a failure: it is recorded as it is. There is no early termination.

### Hardware and software
- **Fir (Alliance), full NVIDIA H100, K = 1 run per GPU** (one run per array task slot; packing
  gave no throughput gain in the Fir preflight). About 430 s per run at H = 1 and 540 s at H = 4.
- One code commit and one locked environment for every run (`requirements-gpu.lock`: torch 2.14.1,
  triton 3.6.0, fla-core 0.6.0 = flash-linear-attention tag v0.6.0, commit 413ad2c). A job fails on
  any mismatch. The GPU kernels are not bit-deterministic, so reruns match within seed noise.
- Each run JSON and `runs.csv` record `gpu` and `cluster`.

---

## 6. Equivalence margin δ = 4.25 points

**Rule (fixed before the pilot).** δ = max(2 points, 1.25 × the pilot SD of the seed-paired difference
acc(Gmax) − acc(G = 1) at m = 4, H = 1). The 2-point floor is the practical-significance floor.
The factor 1.25 with 8 seeds gives a true zero difference an ≈ 87 % chance of passing TOST (simulated).
Test-set noise (2,000 sequences; binomial SE 0.2–0.6 points per band) is negligible next to seed noise.

**Computation.** Pilot stage 2, lr 3e-3 (the chosen LR), H = 1, d_k = 32, N = 128, m = 4, 30k steps.
The seed-paired macro differences acc(G = 32) − acc(G = 1) are:

| Seed | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| G = 1 | .9085 | .6454 | .9901 | .9704 |
| G = 32 | .9674 | .6569 | .9925 | .9474 |
| Difference | +.059 | +.011 | +.002 | −.023 |

Mean +0.0125; sample SD = 0.0342 (3.42 points). The SD was rounded to 3.4 points, so
δ = max(2, 1.25 × 3.4) = **4.25 points (0.0425)**. Without the rounding, the value would be 4.28.
**4.25 is the fixed value**: it is the default `--delta 0.0425` of `analysis/stats.R` at the frozen commit.

---

## 7. Pilot calibration (39 runs, all on Fir H100, all done before this tag)

The pilot set N, d_k, the LR, the step budget and δ. Pilot runs are not used in any confirmatory test.
All pilot runs use m = 4 (b0, b2, b5, b7), within, key_cue on.

**Stage 1. Load sweep (3 runs).** G = 1, H = 1, d_k = 64, lr 1e-3, 10k steps, seed 0, N ∈ {64, 96, 128}.
Test accuracy was 99.7–100 % on every band at every N. G = 1 was at ceiling, and N cannot go above 128 with cued keys.
(The planned N ∈ {16, 32, 64} had already been replaced by the pre-declared fallback {64, 96, 128}: in the
Fir preflight, G = 1 and G = 64 both reached ~100 % by step 3,000 at N ≤ 32.)

**Stage 1b. Capacity probe (4 runs).** N = 128, H = 1, lr 1e-3, 10k steps, seed 0. Macro test accuracy:
d_k = 32: G = 1 66.6 % (b0 .98, b2 .95, b5 .56, b7 .17), G = 32 71.0 % (b7 .004, never left chance);
d_k = 16: G = 1 53.4 %, G = 16 47.8 %. Result: headline d_k = d_v = 32 (DEV-11).

**Stage 1c. Step-budget probe (4 runs).** d_k = 32, N = 128, lr 1e-3, 30k steps, G ∈ {1, 32} × seeds {0, 1}.
Test accuracy b0/b2/b5/b7 (macro):

| | seed 0 | seed 1 |
|---|---|---|
| G = 1 | 1.00/1.00/.004/.004 (0.50); b5, b7 never left chance | .98/.97/.89/.93 (0.94); b7 left chance at step 21,600 |
| G = 32 | 1.00/1.00/.004/.004 (0.50); same | .99/.98/.95/.94 (0.97); b7 left chance at step 1,900 |

The outcomes were bimodal by seed: long memory was learned fully or not at all.

**Stage 2. LR grid with seeds (24 runs).** H = 1, d_k = 32, N = 128, 30k steps,
LR ∈ {5e-4, 1e-3, 3e-3} × G ∈ {1, 32} × seeds 0–3. Macro test accuracy per seed (seeds 0, 1, 2, 3):

| LR | G | Seeds 0 / 1 / 2 / 3 | Mean | Runs with b7 ≥ 0.5 |
|---|---|---|---|---|
| 5e-4 | 1 | .242 / .731 / .858 / .844 | .669 | 2/4 |
| 5e-4 | 32 | .966 / .950 / .706 / .584 | .802 | 2/4 |
| 1e-3 | 1 | .502 / .943 / .926 / .779 | .788 | 2/4 |
| 1e-3 | 32 | .502 / .967 / .640 / .941 | .763 | 2/4 |
| 3e-3 | 1 | .909 / .645 / .990 / .970 | .879 | 3/4 |
| 3e-3 | 32 | .967 / .657 / .993 / .947 | .891 | 3/4 |

Failures are seed-paired across G. The lr 1e-3 seed 0/1 runs reproduce stage 1c exactly. At lr 3e-3 the
slowest successful b7 escape was at step 16,800, which led to the 30k budget (DEV-13). The median wall time
was 431 s per run.

- **LR rule.** If G = 1 and Gmax are best at the same LR, that LR is used for every G; otherwise each G
  gets its own LR from the same grid. Both are best at 3e-3, so **lr = 3e-3 for every G**.
- **δ** = max(2, 1.25 × 3.4) = 4.25 points (section 6).

**Stage 2b. H = 4 cells (4 runs).** H = 4, d_k = 16, N = 128, lr 3e-3, 30k steps, seeds {0, 1}.
Macro accuracy: G = 1 .991/.984, G = 16 .948/.973. All 4 runs learned every band (every band ≥ 0.89;
slowest escape: G = 16 seed 0, b7 at step 13,600). Wall time was 540–545 s per run.

### Go/no-go criteria (fixed before the pilot)
1. The reference-vs-fla kernel tolerance tests pass.
2. G = 1 at m = 4 (H = 1) lands at 50–70 %.
3. Seed SD ≤ 10 points, or bimodality is handled by the success-rate switch.
4. Gmax − G = 1 ≥ 5 points at m = 4.

If 1–3 pass but 4 fails, the study continues under the pre-declared null framing. If 1–3 fail, the idea changes.

### Go/no-go record (verbatim)
> (1) pass; (2) G1 mean 88% at 30k, above the 50–70% band, outcomes bimodal; (3) bimodality →
> pre-registered success-rate switch; (4) G32−G1 = +1.2 < 5 → the pre-declared null framing applies.

**What the null framing means here.** At m = 4 the pilot showed no gap above 5 points between G = 32
and G = 1. So the a priori expected result is the interpretation in row 4 of section 8:
"G = 1 ≈ Gmax everywhere at H = 1". It will be reported as a well-powered null with equivalence and
non-inferiority CIs. The hypotheses and verdict rules are unchanged. Any positive result (e.g. H2a
confirmed) is still reported by its rule. Failing to confirm H2a is the expected outcome, not a failure of the study.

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

All are documented in `DEVIATIONS.md` (planned / implemented / why) and tagged in the code.

| ID | Subject |
|---|---|
| DEV-1 | Failure = NaN/Inf loss only, one rerun; no chance-at-25 % rule; time-to-learn recorded |
| DEV-2 | Attempt suffix `_a{n}` on run names |
| DEV-3 | Token-wise gate samples stored outside git |
| DEV-4 | CPU smoke budget 2,000 steps |
| DEV-5 | Fixed 256-sequence validation set per run |
| DEV-6 | Smoke short band at lags 10–14 |
| DEV-7 | E0 (MQAR) deferred; main grid 312 runs |
| DEV-8 | Extra `runs.csv` columns |
| DEV-9 | Gradient tolerance checked on `fla_chunk` only; H5 on `fla_recurrent` |
| DEV-10 | Multi-cluster policy (H100 only, assigned by seed, cluster recorded, cluster sensitivity) |
| DEV-11 | Headline d_k = d_v = 32, Gmax = 32, N = 128; E3 at H = 4, d_k = 16 |
| DEV-12 | Scale-aware forward tolerance in the kernel tests |
| DEV-13 | 30,000-step budget instead of ~50k |

`DEVIATIONS.md` also lists the design choices that the original design left open (weight decay,
layer details, accuracy definition, condition registry, band-cued keys, gate-initialization test,
software pins, pilot stages, H5 selection).

---

## 10. Analysis code

The analysis is frozen at commit **`836770f1a18305b62e6f0c4bf4de70229b950253`** (the final polish
commit; `prereg.md` is updated by the commits on top of it, which change no analysis file). At
that commit:

| File | Git blob SHA-1 |
|---|---|
| `analysis/stats.R` | `87c2fbe091fb995e6254959aca77379645e0bd98` |
| `analysis/figures.py` | `79c4191dd3d250b8c77756b851567381ac6127c5` |

`git hash-object analysis/stats.R analysis/figures.py` must print these two hashes for the reported
results. Run it with the fixed arguments:

```
python analysis/reproduce.py      # stats.R, then figures.py, on results/runs.csv, results/ablation.csv, results/gates/
Rscript analysis/stats.R --delta 0.0425 --alpha 0.05 --boot 10000   # the defaults
```

The code was run end to end on mock data in the exact `runs.csv` schema (`analysis/mock_runs.py`,
`--scenario effect|null`; `tests/test_analysis.py`). Outputs: `analysis/out/results.json` (verdicts,
every test with its tier and Holm flag, G\*, time-to-learn, R and package versions),
`analysis/out/tables/{tests,verdicts,gstar,descriptives_cells,descriptives_bands,h5_drops,time_to_learn_median,runs_derived}.csv`,
and `analysis/out/figures/` with `h4_gmm.json`.

**How to check a result.** For each hypothesis, find its row in `tables/verdicts.csv`, then the rows of
`tables/tests.csv` with the IDs given in section 2 (`p` raw, `p_holm` adjusted, `ci_lo`/`ci_hi` the
95 % t or profile CI, `ci_boot_lo`/`ci_boot_hi` the bootstrap CI). Apply the rule in section 2.

---

## 11. Deviations after pre-registration

Every change after tag `prereg-v1` to the design, the code that produces or analyses results, the
margins or the outcomes is logged here (and in `DEVIATIONS.md` as a new `DEV-n`), with the date,
what changed, why, and which results it affects.

| Date | ID | What changed | Why | Results affected |
|---|---|---|---|---|
| 2026-11-09 | DEV-14 | The 52 runs left on Fir (all of E3, and E2-ctrl G = 32 seeds 4–7) were rerun on Narval A100-40GB as E3a100, E2a100 (the E2 cells H3 compares against) and E2ctrla100 (G ∈ {1, 32}, seeds 4–7). The configs are identical except for the exp name, and the commit is tag `rescue-v1`. H3 compares E3a100 with E2a100. H2b pairs are H100 seeds 0–3 plus A100 seeds 4–7, with GPU type added as a covariate in a secondary test. For H2b and H3, only seeds whose runs all completed are used (failed runs count as completed); with fewer than 6 such seeds the test is not evaluated. Each test reports its n. A new exploratory cross-hardware comparison sits outside Holm. The H5 ablation runs on Narval A100 from the Fir checkpoints. Analysis code is at commit `ae1ad43f121f1d17346b9e7a0b56ffa1503114c3` (stats.R blob `f6473f5eeeef69f75b623d42f5e0ac7a3263d968`, figures.py blob `1f606918a66700a19a6990ed219f6fe5a201a8c9`). Full text: `DEVIATIONS.md` DEV-14. | The runs were stuck in the Fir queue for a week, and Fir has an outage on Nov 17. Decided before any E3 or A100 result existed. | H2b, H3 (data and hardware), H5 (hardware); figures `e3_acc_vs_HG` and the E2-ctrl overlay of `e2_headline`. δ, α, the Holm family and every other test are unchanged. |
| 2026-11-11 | DEV-15 | The 52 registered H100 runs (all of E3, E2-ctrl G = 32 seeds 4–7) run on Nibi H100 (job 26940239) at prereg-v1 (`2c7785d`), with configs and run names unchanged (manifest sha256 `ee3bb27e…3f35`). This supersedes DEV-14's "no H100 robustness branch" and its statement above that no H100 E3 runs exist. For H3 and for H2b separately, the primary data is chosen at the cutoff 2026-11-20 23:59 (America/Toronto), with failed runs counting as existing: H100 if all 52 H100 runs exist; else A100 if it has ≥ 6 complete seeds (DEV-14 rule); else H100 if it has ≥ 6 complete seeds; else not evaluated. The committed `results/dev15_cutoff.json` (built by `scripts/dev15_cutoff.py` from file names and mtimes only; no metrics) records the seeds complete at the cutoff per test and set, and sets stats.R `--dev15`. The primary test uses exactly those seeds; seeds completed later go into a secondary all-seeds sensitivity, outside Holm. Every non-primary set is reported as a secondary cross-hardware replication, outside Holm. Analysis code: stats.R blob `0b3717bacaebeb8326dc056cfb8fbbff4bc13c77`, figures.py blob `1b1edf5dbe5d9d611ee7c5ebaa5d5429224f70e6`. | Scheduling only: per-cluster fairshare, low Narval priority. Decided after interim H1/H2a/H5 results and before any E3 result existed on either hardware (interim E2-ctrl cell means for H100 seeds 0–3 had been computed; the H2b test had not). | H2b, H3 (data source only); new secondary H3_rep_*, H2b_rep_*, H3_allseeds, H2b_allseeds. Holm family, δ, α and all other tests unchanged. |
| 2026-11-12 | DEV-16 | Figure `e2_headline`: the E2-ctrl legend is built from the plotted runs (seeds per GPU type, from runs.csv `gpu`) instead of fixed text. Data selection unchanged. figures.py blob `acc0cc0b03add0819a567ec9d85dde06b4dedef5`; stats.R unchanged. | The fixed legend named seeds that were not plotted, and the DEV-15 text did not list the seeds. | Figure label only. No data, test, number or other figure changes (checked on the mock data). |
| 2026-11-14 | DEV-17 | DEV-15 cutoff moved from 2026-11-20 23:59 to 2026-11-14 23:59 (America/Toronto). Rule, sets, seeds, replications, sensitivities, Holm family, δ and α unchanged. stats.R blob `aaf77beb83b26b721bd2d1ef48430e75c6c0aee5` (cutoff constant and a comment); figures.py unchanged. | All runs on both clusters had completed (Nibi 26940239: 26/26; Narval 8866475: 19 completed, 19–25 cancelled as planned; Narval 9024003: 14/14), so no run file can appear before the old date. Decided before any E3 or rescue result had been viewed. | None: the selection cannot change (all 52 H100 tail runs exist, so H100 is primary under either date). Timing only. |
| 2026-11-14 | Obs. a–g | Observations logged after an independent audit of tag `results-v1`. Nothing in §1–10, the design, stats.R, figures.py, δ, α, the Holm family or any verdict changes. (a) Post hoc exploratory analyses, not registered: `analysis/exploratory/diagnostics.py` (written 2026-11-11, after the interim H1, H2a and H5 results had been viewed; figure F9 and the A1 output added 2026-11-14) and `analysis/exploratory/kernel_range_check.py`; outputs in `results/final/exploratory/`. (b) Erratum to §5: E3 has ~0.68 M parameters (679,600–680,008), not ~0.63 M, and twice the key/value width of the H = 1 models. (c) The rescue run JSONs' `prereg_tag` names the registration (`prereg-v1`); their code commit is `rescue-v1`, per `git_sha`. (d) DEV-17 addendum: the cutoff record was written at 13:16 on 2026-11-14, before the 23:59 cutoff and after every run had completed. (e) The SD of the seed-paired differences is ~10.8 points (pilot: 3.4), so the equivalence tests are underpowered and §7's "well-powered null" reading does not hold at m ≥ 4. (f) Same-seed runs share data but not all initial weights (26 of 43 parameter tensors differ). (g) Kernel-range check: the 11 runs with a gate group below a mean log-decay of −10 (outside the range `fla_chunk` was tested in), re-scored on the fp32 reference recurrence, match their recorded per-band accuracies within 0.83 points (criterion fixed beforehand: 1 point). Full text: `DEVIATIONS.md`, "Observations". | An independent audit of `results-v1` found these unlogged or misstated. Recorded after the final analysis. | No data, test, number or verdict changes. Interpretation only: H2b and G\* (e), H3 (b). (a) and (g) add exploratory outputs. |
| 2026-11-14 | Cleanup | Release cleanup, in the commit that adds this row (parent `eeb9a25`). `analysis/stats.R`, `analysis/figures.py` and `src/` change in comments and docstrings only: before and after, every Python file gives the same `ast.dump` once docstrings are removed, and `stats.R` gives the same `deparse(parse(keep.source = FALSE))`. New blobs: stats.R `361b0029c7ea3869069f4230bbf82139b7c8b48c`, figures.py `55f0af9acfc76586eaaa3273bda7780670f83782`. Around them: `analysis/reproduce.py` now rebuilds the final analysis with one command (inputs in `results/final/`, `--dev15 results/dev15_cutoff.json`, then the exploratory diagnostics and `numbers.tex`) and records relative paths only; `analysis/paper_numbers.py` adds two macros (GPU-hours for H100 and for A100) and leaves the other 447 unchanged; the unused `scripts/bench_tasks.py` is removed; `results/gates/` and `results/final/numbers.tex` are committed; cluster scripts: ACCOUNT required, MAIL_USER optional, no personal defaults (commit `4a87fba`). | Public release: code a student can read, one documented reproduction command, no machine-specific paths. | None. Rerun on the final data, every table, figure, exploratory output and existing macro is identical to `eeb9a25`. The only differences are the `runs_csv` path string in `results.json`, the path line of `collect.log` and `paper_numbers.log`, and the creation date embedded in the figure PDFs (the committed PDFs are kept). |
| 2026-11-14 | Simplify | Simplification pass on branch `simplify` (parent `7967f31`). No registered blob changes: `analysis/stats.R` (`361b0029c7ea3869069f4230bbf82139b7c8b48c`) and `analysis/figures.py` (`55f0af9acfc76586eaaa3273bda7780670f83782`) are untouched. `src/` changes in comments and docstrings only: every file gives the same `ast.dump` once docstrings are removed. Removed, as never used for a reported run: `scripts/shard_manifest.py`, `scripts/collect_gates.py` and the `lr_by_G` option of `scripts/make_grid.py`; `make_grid.py` gives the same rows for every set and pilot stage as before, and the main, uncued and rescue manifests still regenerate byte for byte. `analysis/paper_numbers.py` defaults to the final inputs and no longer hides a failed model import; `scripts/collect.py` reads the run-JSON fields directly (`runs.csv` regenerates byte for byte from the 479 run JSONs); `analysis/reproduce.py` drops a redundant check that its input files exist. Tests: 338 → 318, removing duplicates, near-identical parameters and trivial checks; every check of the task generator, the kernels, gate initialization, determinism, the test-set hashes and the statistics is still made. | A repository a student can read. | None. Rerun on the final data, every table, JSON, log, PNG and macro is byte-identical to `7967f31`; the figure PDFs differ only in their embedded creation date (the committed PDFs are kept). |
| 2026-11-16 | DEV-18 | Figure presentation (titles, sizes, units, legends, layout; no data change) in `figures.py`. The paper's five figures are drawn at their printed size with 8 pt text, without titles inside them, with accuracy in per cent (×100), one legend above the panels, panel labels (a), (b) and one colour per lag band. `h4_half_lives` is a 2 × 2 grid with x ticks at 16, 128 and 1,024 tokens (plus 1, 10⁴, 10⁶, 10⁸) instead of 16, 64, 256 and 1,024, and in its m = 8 panel a label on every second band (b0, b2, b5, b7) instead of on all eight. `ttl_curves` takes the new text sizes only. figures.py blob `b2aef552ec3d682e91de90677dfa376790cfa4e3`; stats.R unchanged. Full text: `DEVIATIONS.md` DEV-18. | The figures were hard to read at the size the paper prints them: small text, titles that repeated the captions, a legend over data, tick and band labels printed over each other, and accuracy as a fraction where the text gives per cent. | Presentation of the six figures of `figures.py` only. No data, test, number, verdict or claim changes: every figure plots the same arrays as before (accuracy rescaled by 100), `h4_gmm.json` and the figure list in `figures.log` are byte-identical, `results.json` and the tables are untouched, and `numbers.tex` regenerates byte for byte. |
