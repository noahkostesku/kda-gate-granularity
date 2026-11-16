#!/usr/bin/env Rscript
# Statistics for the KDA gate-granularity study: every test and verdict rule of prereg.md §2-§3.
#
#   Rscript analysis/stats.R [--runs results/runs.csv] [--ablation results/ablation.csv]
#                            [--out analysis/out] [--boot 10000] [--delta 0.0425] [--alpha 0.05]
#                            [--dev15 results/dev15_cutoff.json]
#
# Inputs
#   runs.csv      one row per run x band (scripts/collect.py FIELDS)
#   ablation.csv  one row per run x condition x band (H5, eval only):
#                 run_id, condition {long,random,short}, band_id, acc_ablated, acc_baseline
#                 (run_id as in runs.csv; long/short = the 20 % longest / shortest half-life groups)
# Outputs: <out>/results.json, <out>/tables/*.csv
#
# For a first-time reader
#   One training run is one data point. Runs with the same seed were trained on the same data, so
#   two settings (say G = 1 and G = 32) are compared by pairing their runs seed by seed and testing
#   the per-seed differences in accuracy. The kinds of test used below:
#     non-inferiority  "A is not worse than B by more than delta": the confidence interval (CI) of
#                      acc(A) - acc(B) must lie above -delta.
#     equivalence      "A and B differ by less than delta in either direction". Done as TOST, two
#                      one-sided tests: the CI must lie inside (-delta, +delta).
#     Holm             a correction for running several tests at once. The p-values of the 8
#                      confirmatory tests are adjusted so that the chance of any false positive
#                      among them stays at alpha.
#     bootstrap        resampling the seeds with replacement (10,000 times) to get a CI without
#                      assuming a distribution.
#     mixed model      a regression with a random intercept per seed (glmer, lmer): H2a and H3.
#     IUT              intersection-union test: a claim that needs several tests to pass at once
#                      takes the largest of their p-values (H3).
#   delta (0.0425 = 4.25 accuracy points) is the pre-registered margin for "practically the same";
#   alpha = 0.05. G* is the smallest G that is non-inferior to the largest G.
#
# Unit = run. Run accuracy = macro accuracy (mean test_acc over the run's bands). Every run is
# used; failed runs (NaN/Inf loss, DEV-1) are kept, never successful, and a missing test_acc is
# set to chance (1/256). Gmax = the largest G in the comparison (32 under DEV-11; the original
# design had 64).
#
# Tiers (every test carries one):
#   confirmatory  the 8 Holm-corrected tests (H1 b0/b7/b3, H2a, H2b, H3, H5 x2) and the G*
#                 non-inferiority tests (part of the H2a verdict, outside Holm)
#   secondary     paired bootstrap CIs, all-bands-learned rate, H2a LMM on logit accuracy,
#                 H2a with a cluster fixed effect, H2b with GPU type as a covariate (DEV-14)
#   exploratory   time-to-learn (Cox, Kaplan-Meier medians), cross-hardware replication (DEV-14);
#                 outside Holm
#
# DEV-14 (post-registration, DEVIATIONS.md; prereg.md section 11): E3 and E2-ctrl G=32 seeds 4-7
# were rerun on Narval A100 as E3a100, E2a100 (the E2 cells H3 compares against) and E2ctrla100
# (G {1, 32}, seeds 4-7). H3 = E3a100 vs E2a100. H2b pairs = E2ctrl seeds 0-3 (H100) + E2ctrla100
# seeds 4-7 (A100). For H2b and H3 a seed is used only if every run of that comparison exists for
# it (failed runs count); with fewer than MIN_SEEDS such seeds the test is not evaluated.
#
# DEV-15 (post-registration, DEVIATIONS.md; prereg.md section 11): the 52 registered H100 runs (all of
# E3, E2-ctrl G = 32 seeds 4-7) also run, at prereg-v1. With --dev15 <cutoff json> (the committed
# record of which runs and seeds were complete at 2026-11-14 23:59 Toronto (DEV-17), built from file names by
# scripts/dev15_cutoff.py, no metrics), H3 and H2b each take their
# primary data by this rule: H100 if all 52 H100 runs existed at the cutoff; else A100 (the DEV-14
# data) if it had >= MIN_SEEDS complete seeds; else H100 if it had >= MIN_SEEDS complete seeds; else
# not evaluated. H100 data: H3 = E3 vs E2 (H = 1 cells), H2b = E2ctrl seeds 0-7. The primary test
# uses exactly the seeds the record lists as complete at the cutoff; seeds of the primary set that
# completed later enter a secondary all-seeds sensitivity (H3_allseeds, H2b_allseeds). Every set
# that is not primary is a secondary replication on all its complete seeds (H3_rep_<hw>,
# H2b_rep_<hw>). All of these are outside Holm. Without --dev15, H2b and H3 follow DEV-14 alone.
#
# Paired tests follow each hypothesis's verdict wording (prereg.md §2):
#   H1, G*      non-inferiority: the 95 % t CI of acc(G) - acc(Gmax) lies above -delta; p = one-sided
#               paired t-test of H0: mean <= -delta (p < 0.025 <=> CI lower bound > -delta). H1 bands
#               also need Holm-adjusted p < alpha.
#   H2b, H3a    equivalence (TOST): two one-sided paired t-tests at alpha (H0: mean <= -delta,
#               H0: mean >= +delta), p = max of the two (the (1 - 2 alpha) CI lies inside +-delta).
# Every paired test reports the 95 % t CI and a paired bootstrap 95 % CI.
suppressPackageStartupMessages({
  library(lme4)
  library(survival)
  library(boot)
  library(jsonlite)
})

CHANCE <- 1 / 256     # accuracy of guessing: 256 possible values
SUCCESS_ACC <- 0.90   # success: macro acc >= 90 % (primary outcome, prereg.md §3)
LEARNED_ACC <- 0.50   # band learned: band acc >= 0.5 (secondary outcome, prereg.md §3)
BOOT_SEED <- 4451L    # seed of every bootstrap, so the CIs are reproducible
# the 8 confirmatory tests that share the Holm correction
HOLM_FAMILY <- c("H1_b0", "H1_b7", "H1_b3", "H2a", "H2b", "H3", "H5_long_vs_random",
                 "H5_long_vs_short")
# DEV-14
RESCUE_EXPS <- c("E3a100", "E2a100", "E2ctrla100")    # Narval A100
MAIN_EXPS <- c("E1", "E2", "E2ctrl", "E3", "uncued")  # H100
MIN_SEEDS <- 6L  # H2b, H3: complete seeds needed, else not evaluated
# DEV-15
stopifnot(length(HOLM_FAMILY) == 8L, !any(grepl("_rep", HOLM_FAMILY)))  # replications never join Holm
DEV15_TAIL_N <- 52L                            # all of E3 (48) + E2ctrl G = 32 seeds 4-7 (4), H100
DEV15_CUTOFF <- "2026-11-14T23:59:00-05:00"    # America/Toronto (EST); DEV-17, was 2026-11-20

# ---------------------------------------------------------------- arguments
# Command-line arguments as --key value pairs; the defaults are the pre-registered settings.
parse_args <- function(argv) {
  args <- list(runs = "results/runs.csv", ablation = "results/ablation.csv",
               out = "analysis/out", boot = "10000", delta = "0.0425", alpha = "0.05", dev15 = "")
  if (length(argv) %% 2 != 0) stop("arguments come in --key value pairs")
  for (i in seq(1, length(argv), by = 2)) {
    key <- sub("^--", "", argv[i])
    if (!key %in% names(args)) stop("unknown argument ", argv[i])
    args[[key]] <- argv[i + 1]
  }
  args$boot <- as.integer(args$boot)
  args$delta <- as.numeric(args$delta)
  args$alpha <- as.numeric(args$alpha)
  args
}
ARGS <- parse_args(commandArgs(trailingOnly = TRUE))
DELTA <- ARGS$delta
ALPHA <- ARGS$alpha
B <- ARGS$boot
dir.create(file.path(ARGS$out, "tables"), recursive = TRUE, showWarnings = FALSE)

# ---------------------------------------------------------------- data
# runs.csv has one row per run x band (`long`). It is collapsed to one row per run (`runs`) with
# the macro accuracy and the two yes/no outcomes: success (macro accuracy >= 0.90) and all_learned
# (every band >= 0.50).
RUN_COLS <- c("run_id", "exp", "H", "d_k", "G", "m", "mixture", "key_cue", "band_id", "seed",
              "lr", "steps", "test_acc", "n_queries", "steps_to_leave_chance_band", "failed",
              "cluster", "gpu")
long <- read.csv(ARGS$runs, stringsAsFactors = FALSE)
missing <- setdiff(RUN_COLS, names(long))
if (length(missing)) stop("runs.csv lacks columns: ", paste(missing, collapse = ", "))
long$failed <- as.logical(long$failed)
long$acc <- ifelse(is.na(long$test_acc), CHANCE, long$test_acc)
long$cluster <- as.character(long$cluster)
long$gpu <- as.character(long$gpu)

runs <- do.call(rbind, lapply(split(long, long$run_id), function(d) {
  d <- d[order(d$band_id), ]
  data.frame(run_id = d$run_id[1], exp = d$exp[1], H = d$H[1], d_k = d$d_k[1], G = d$G[1],
             m = d$m[1], mixture = d$mixture[1], key_cue = d$key_cue[1], lr = d$lr[1],
             seed = d$seed[1], steps = d$steps[1], cluster = d$cluster[1], gpu = d$gpu[1],
             failed = d$failed[1],
             bands = paste(d$band_id, collapse = "-"), acc = mean(d$acc),
             min_band_acc = min(d$acc), n_queries = sum(d$n_queries),
             acc_imputed = any(is.na(d$test_acc)), stringsAsFactors = FALSE)
}))
rownames(runs) <- NULL
runs$success <- as.integer(!runs$failed & runs$acc >= SUCCESS_ACC)
runs$all_learned <- as.integer(!runs$failed & runs$min_band_acc >= LEARNED_ACC)
# logit accuracy for the linear mixed models; accuracies of exactly 0 or 1 are pulled in by half a
# query so the logit stays finite
eps <- 0.5 / runs$n_queries
runs$logit_acc <- qlogis(pmin(pmax(runs$acc, eps), 1 - eps))
runs$log2G <- log2(runs$G)
runs$log2m <- log2(runs$m)
# DEV-14: GPU type per run; the rescue experiments must be on A100, the registered ones on H100
runs$hw <- ifelse(grepl("A100", runs$gpu), "A100", ifelse(grepl("H100", runs$gpu), "H100", runs$gpu))
bad_hw <- runs[(runs$exp %in% RESCUE_EXPS & runs$hw != "A100") |
               (runs$exp %in% MAIN_EXPS & runs$hw != "H100"), ]
if (nrow(bad_hw)) stop("DEV-14: ", nrow(bad_hw), " runs on the wrong GPU type, e.g. ",
                       bad_hw$run_id[1], " on ", bad_hw$gpu[1])

# DEV-15: the cutoff record (scripts/dev15_cutoff.py, from file names only). It lists, per test and
# per set, the seeds that were complete at the cutoff, and picks the primary set (rule in the
# header). The primary test uses exactly those seeds; seeds completed later enter a secondary
# all-seeds sensitivity (<test>_allseeds). runs.csv may hold more complete runs than the record,
# never fewer.
is_tail <- (runs$exp == "E3" & runs$hw == "H100") |
           (runs$exp == "E2ctrl" & runs$G == 32 & runs$seed %in% 4:7)
DEV15 <- NULL
if (nzchar(ARGS$dev15)) {
  cut <- fromJSON(ARGS$dev15)
  if (!identical(cut$cutoff, DEV15_CUTOFF)) stop("DEV-15: the cutoff record is for ", cut$cutoff,
                                                  ", not ", DEV15_CUTOFF)
  tp <- cut$h100_tail_present
  if (!(is.numeric(tp) && length(tp) == 1 && tp == round(tp) && tp >= 0 && tp <= DEV15_TAIL_N))
    stop("DEV-15: h100_tail_present must be 0-52")
  cut_seeds <- list()
  for (h in c("h3", "h2b")) for (src in c("a100", "h100")) {
    s <- cut[[h]][[paste0(src, "_complete_seeds")]]
    s <- if (is.null(s) || length(s) == 0) integer(0) else unlist(s)
    if (!is.numeric(s) || any(s != round(s)) || anyDuplicated(s) || any(s < 0 | s > 7))
      stop("DEV-15: ", h, "$", src, "_complete_seeds must be distinct seeds 0-7")
    cut_seeds[[h]][[src]] <- sort(as.integer(s))
  }
  if (sum(is_tail) < tp)
    stop(sprintf("DEV-15: the cutoff record has %d H100 tail runs, runs.csv only %d", tp, sum(is_tail)))
  dev15_rule <- function(h) {
    na <- length(cut_seeds[[h]]$a100); nh <- length(cut_seeds[[h]]$h100)
    if (tp == DEV15_TAIL_N) c(primary = "h100", branch = "all 52 H100 runs at the cutoff")
    else if (na >= MIN_SEEDS) c(primary = "a100", branch = sprintf(
      "A100: %d complete seeds at the cutoff (>= %d; DEV-14 rule)", na, MIN_SEEDS))
    else if (nh >= MIN_SEEDS) c(primary = "h100", branch = sprintf(
      "H100: %d complete seeds at the cutoff (>= %d), A100 %d", nh, MIN_SEEDS, na))
    else c(primary = "none", branch = sprintf(
      "none: %d of 52 H100 runs, %d complete A100 and %d complete H100 seeds at the cutoff (minimum %d)",
      tp, na, nh, MIN_SEEDS))
  }
  DEV15 <- list(cutoff = cut$cutoff, h100_tail_present = tp, h100_tail_in_runs = sum(is_tail),
                h3 = as.list(dev15_rule("h3")), h2b = as.list(dev15_rule("h2b")))
  # every seed complete at the cutoff is still complete in runs.csv
  dev15_seed_check <- function(h, src, seeds_now) {
    lost <- setdiff(cut_seeds[[h]][[src]], seeds_now)
    if (length(lost)) stop(sprintf("DEV-15: %s %s seeds %s are complete in the cutoff record but not in runs.csv",
                                   h, toupper(src), paste(lost, collapse = ",")))
  }
  # one exact GPU model within each H100 comparison (DEV-10, DEV-15: Fir and Nibi H100 80GB HBM3)
  dev15_one_model <- function(label, x) {
    models <- unique(x$gpu[x$hw == "H100"])
    if (length(models) > 1) stop("DEV-15: ", label, " mixes H100 models: ", paste(models, collapse = " / "))
  }
  dev15_clusters <- function(x) as.list(tapply(x$cluster, x$exp, function(v) paste(sort(unique(v)), collapse = ",")))
} else if (any(is_tail)) {
  message("DEV-15: ", sum(is_tail), " H100 tail runs (E3, E2ctrl G=32 s4-7) in runs.csv but no --dev15 ",
          "cutoff record: H2b and H3 follow DEV-14 alone")
}
write.csv(runs, file.path(ARGS$out, "tables", "runs_derived.csv"), row.names = FALSE)

# ---------------------------------------------------------------- descriptives (every cell)
# A cell is one experimental setting (experiment, H, d_k, G, m, bands, ...). Per cell: n, mean, SD,
# median, min, max of run accuracy, and the success rates. Written per cell and per cell x band.
CELL <- c("exp", "H", "d_k", "G", "m", "bands", "mixture", "key_cue", "lr")
describe <- function(x) c(n = length(x), mean = mean(x), sd = if (length(x) > 1) sd(x) else NA,
                          median = median(x), min = min(x), max = max(x))
cells <- split(runs, runs[CELL], drop = TRUE)
desc <- do.call(rbind, lapply(cells, function(d) {
  data.frame(d[1, CELL], t(describe(d$acc)), n_failed = sum(d$failed),
             success_rate = mean(d$success), all_learned_rate = mean(d$all_learned),
             row.names = NULL)
}))
desc <- desc[do.call(order, desc[CELL]), ]
write.csv(desc, file.path(ARGS$out, "tables", "descriptives_cells.csv"), row.names = FALSE)

long_cell <- merge(long, runs[c("run_id", "bands")], by = "run_id")
band_cells <- split(long_cell, long_cell[c(CELL, "band_id")], drop = TRUE)
desc_band <- do.call(rbind, lapply(band_cells, function(d) {
  data.frame(d[1, c(CELL, "band_id")], t(describe(d$acc)),
             learned_rate = mean(!d$failed & d$acc >= LEARNED_ACC), row.names = NULL)
}))
desc_band <- desc_band[do.call(order, desc_band[c(CELL, "band_id")]), ]
write.csv(desc_band, file.path(ARGS$out, "tables", "descriptives_bands.csv"), row.names = FALSE)

# ---------------------------------------------------------------- helpers
# tost: equivalence test on paired differences d. Two one-sided t-tests against -delta and +delta;
# p = the larger of the two; pass if p < alpha. Also returns the ordinary 95 % CI and the
# (1 - 2 alpha) CI that TOST compares with +-delta.
tost <- function(d, delta = DELTA, alpha = ALPHA) {
  d <- d[!is.na(d)]
  n <- length(d)
  out <- list(n = n, estimate = if (n) mean(d) else NA, sd = NA, ci95 = c(NA, NA),
              ci_tost = c(NA, NA), p_lower = NA, p_upper = NA, p = NA, pass = NA)
  if (n < 2) return(out)
  m <- mean(d); s <- sd(d); se <- s / sqrt(n); df <- n - 1
  if (s == 0) {  # every pair identical: the t statistic is infinite
    p_lo <- as.numeric(m <= -delta); p_hi <- as.numeric(m >= delta)
    ci95 <- ci_t <- c(m, m)
  } else {
    p_lo <- pt((m + delta) / se, df, lower.tail = FALSE)
    p_hi <- pt((m - delta) / se, df)
    ci95 <- m + c(-1, 1) * qt(0.975, df) * se
    ci_t <- m + c(-1, 1) * qt(1 - alpha, df) * se
  }
  modifyList(out, list(sd = s, ci95 = ci95, ci_tost = ci_t, p_lower = p_lo, p_upper = p_hi,
                       p = max(p_lo, p_hi), pass = max(p_lo, p_hi) < alpha))
}

# noninf: non-inferiority test on paired differences d. One-sided t-test of "mean <= -delta";
# pass if the 95 % CI lies above -delta.
noninf <- function(d, delta = DELTA) {
  d <- d[!is.na(d)]
  n <- length(d)
  out <- list(n = n, estimate = if (n) mean(d) else NA, sd = NA, ci95 = c(NA, NA), p = NA, pass = NA)
  if (n < 2) return(out)
  m <- mean(d); s <- sd(d); se <- s / sqrt(n); df <- n - 1
  if (s == 0) {  # every pair identical: the t statistic is infinite
    p <- as.numeric(m <= -delta); ci95 <- c(m, m)
  } else {
    p <- pt((m + delta) / se, df, lower.tail = FALSE)
    ci95 <- m + c(-1, 1) * qt(0.975, df) * se
  }
  modifyList(out, list(sd = s, ci95 = ci95, p = p, pass = ci95[1] > -delta))
}

# boot_mean_ci: percentile bootstrap 95 % CI of the mean of d (B resamples, fixed seed).
boot_mean_ci <- function(d, seed = BOOT_SEED) {
  d <- d[!is.na(d)]
  if (length(d) < 2) return(c(NA, NA))
  if (sd(d) == 0) return(rep(mean(d), 2))
  set.seed(seed)
  bt <- boot(d, function(x, i) mean(x[i]), R = B)
  as.numeric(boot.ci(bt, conf = 0.95, type = "perc")$percent[4:5])
}

# paired by seed: acc(cell a) - acc(cell b); also by (seed, m) then averaged over m when by_m
paired <- function(a, b, by = "seed", outcome = "acc") {
  for (x in list(a, b)) if (anyDuplicated(x[by])) stop("two runs share ", paste(by, collapse = "/"))
  mm <- merge(a[c(by, outcome)], b[c(by, outcome)], by = by, suffixes = c("_a", "_b"))
  d <- mm[[paste0(outcome, "_a")]] - mm[[paste0(outcome, "_b")]]
  if (identical(by, "seed")) return(setNames(d, mm$seed))
  agg <- tapply(d, mm$seed, mean)
  setNames(as.numeric(agg), names(agg))
}

# Every test is stored in TESTS under its id, with the same fields (tier, method, n, estimate,
# CIs, p, pass, note), so tests.csv and results.json have one row per test. add_test records a
# test that ran; absent records one that could not run, with the reason.
TESTS <- list()
add_test <- function(id, hypothesis, tier, method, n = NA, estimate = NA, ci = c(NA, NA),
                     ci_boot = c(NA, NA), p = NA, pass = NA, note = "", extra = list()) {
  TESTS[[id]] <<- c(list(id = id, hypothesis = hypothesis, tier = tier,
                         holm = id %in% HOLM_FAMILY, method = method, n = n, estimate = estimate,
                         ci_lo = ci[1], ci_hi = ci[2], ci_boot_lo = ci_boot[1],
                         ci_boot_hi = ci_boot[2], p = p, p_holm = NA, pass = pass, note = note),
                    extra)
}
absent <- function(id, hypothesis, why, tier = "confirmatory") {
  add_test(id, hypothesis, tier, "not run", note = why)
}

# tost_test / noninf_test: run the test on the differences d and record it under `id`.
tost_test <- function(id, hypothesis, d, what, tier = "confirmatory") {
  r <- tost(d)
  if (r$n < 2) return(absent(id, hypothesis, paste("fewer than 2 seed pairs for", what), tier))
  add_test(id, hypothesis, tier, sprintf("paired TOST (two one-sided t-tests), delta = %g", DELTA),
           n = r$n, estimate = r$estimate, ci = r$ci95, ci_boot = boot_mean_ci(d), p = r$p,
           pass = r$pass, note = what,
           extra = list(sd_diff = r$sd, ci_tost_lo = r$ci_tost[1], ci_tost_hi = r$ci_tost[2],
                        p_lower = r$p_lower, p_upper = r$p_upper))
  r
}

noninf_test <- function(id, hypothesis, d, what, tier = "confirmatory") {
  r <- noninf(d)
  if (r$n < 2) return(absent(id, hypothesis, paste("fewer than 2 seed pairs for", what), tier))
  add_test(id, hypothesis, tier,
           sprintf("paired non-inferiority: 95%% t CI above -delta, one-sided t-test vs -delta = %g", -DELTA),
           n = r$n, estimate = r$estimate, ci = r$ci95, ci_boot = boot_mean_ci(d), p = r$p,
           pass = r$pass, note = what, extra = list(sd_diff = r$sd))
  r
}

# profile_ci: profile-likelihood 95 % CI of one mixed-model coefficient; Wald CI if profiling fails.
profile_ci <- function(fit, parm) {
  ci <- tryCatch(suppressMessages(suppressWarnings(confint(fit, parm = parm, method = "profile"))),
                 error = function(e) NULL)
  if (!is.null(ci) && all(is.finite(ci))) return(list(ci = as.numeric(ci), type = "profile"))
  ci <- suppressMessages(suppressWarnings(confint(fit, parm = parm, method = "Wald")))
  list(ci = as.numeric(ci), type = "Wald (profile failed)")
}

# fit_warnings: fit a model, catching its errors, warnings and messages instead of printing them.
# singular_note: those messages as one string for the test's note, plus "singular fit" if so.
fit_warnings <- function(expr) {
  msgs <- character()
  val <- withCallingHandlers(tryCatch(expr, error = function(e) { msgs <<- c(msgs, conditionMessage(e)); NULL }),
                             warning = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning") },
                             message = function(m) { msgs <<- c(msgs, trimws(conditionMessage(m))); invokeRestart("muffleMessage") })
  list(fit = val, warnings = unique(msgs))
}
singular_note <- function(fw) {
  w <- fw$warnings
  if (!is.null(fw$fit) && isSingular(fw$fit)) w <- c(w, "singular fit")
  paste(w, collapse = "; ")
}

# ---------------------------------------------------------------- H1 (E1 b0, b7; E2 m=1 b3)
# H1: with a single lag band (m = 1), one gate per head is enough. For each of three bands, is
# G = 1 non-inferior to the largest G?
e1 <- runs[runs$exp == "E1", ]
e2 <- runs[runs$exp == "E2" & runs$H == 1 & runs$mixture == "within", ]
h1_sets <- list(H1_b0 = e1[e1$bands == "0", ], H1_b7 = e1[e1$bands == "7", ],
                H1_b3 = e2[e2$m == 1 & e2$bands == "3", ])
for (id in names(h1_sets)) {
  d <- h1_sets[[id]]
  hyp <- "H1: at m=1, G=1 non-inferior to Gmax (95% CI of the difference above -delta)"
  if (!nrow(d) || !any(d$G == 1)) { absent(id, hyp, "no runs"); next }
  gmax <- max(d$G)
  noninf_test(id, hyp, paired(d[d$G == 1, ], d[d$G == gmax, ]),
            sprintf("%s: acc(G=1) - acc(G=%d), %s", sub("H1_", "", id), gmax,
                    if (id == "H1_b3") "E2 m=1" else "E1"))
}

# ---------------------------------------------------------------- G* (E2) and its seed bootstrap
# G*(m): for each number of bands m, the smallest G that is non-inferior to the largest G (Gmax if
# none is). Its uncertainty comes from resampling the seeds: G* is recomputed on every resample.
gstar_of <- function(W, glevels) {  # W: seeds x G accuracy matrix (columns = glevels)
  gmax <- max(glevels)
  for (g in glevels[glevels < gmax]) {
    r <- noninf(W[, as.character(g)] - W[, as.character(gmax)])
    if (isTRUE(r$pass)) return(g)
  }
  gmax
}
gstar <- list(); gstar_rows <- list()
m_levels <- sort(unique(e2$m))
if (nrow(e2)) {
  glevels <- sort(unique(e2$G)); gmax <- max(glevels)
  seeds <- sort(unique(e2$seed))
  W <- lapply(setNames(m_levels, m_levels), function(m) {
    mat <- matrix(NA_real_, length(seeds), length(glevels),
                  dimnames = list(seeds, as.character(glevels)))
    d <- e2[e2$m == m, ]
    mat[cbind(match(d$seed, seeds), match(d$G, glevels))] <- d$acc
    mat
  })
  for (m in m_levels) for (g in glevels[glevels < gmax]) {
    id <- sprintf("Gstar_m%d_G%d", m, g)
    dd <- W[[as.character(m)]][, as.character(g)] - W[[as.character(m)]][, as.character(gmax)]
    noninf_test(id, "G*: smallest G whose 95% CI of acc(G) - acc(Gmax) lies above -delta", dd,
                   sprintf("E2 m=%d: acc(G=%d) - acc(G=%d)", m, g, gmax))
  }
  point <- sapply(W, gstar_of, glevels = glevels)
  set.seed(BOOT_SEED)
  bt <- boot(seq_along(seeds), function(x, i) sapply(W, function(w) gstar_of(w[i, , drop = FALSE], glevels)),
             R = B)
  bs <- bt$t
  colnames(bs) <- names(W)
  for (j in seq_along(m_levels)) {
    v <- bs[, j]
    gstar_rows[[j]] <- data.frame(m = m_levels[j], G_star = point[j],
                                  boot_median = quantile(v, 0.5, type = 1, names = FALSE),
                                  ci_lo = quantile(v, 0.025, type = 1, names = FALSE),
                                  ci_hi = quantile(v, 0.975, type = 1, names = FALSE),
                                  t(sapply(glevels, function(g) mean(v == g))) |>
                                    as.data.frame() |> setNames(paste0("p_boot_G", glevels)))
  }
  gtab <- do.call(rbind, gstar_rows)
  ordered_m <- order(m_levels)
  monotone_boot <- apply(bs[, ordered_m, drop = FALSE], 1, function(v) all(diff(v) >= 0))
  first_last <- bs[, length(m_levels)] > bs[, 1]
  med <- gtab$boot_median[ordered_m]
  gstar <- list(G_levels = glevels, G_max = gmax, n_seeds = length(seeds), table = gtab,
                boot_median_nondecreasing = all(diff(med) >= 0),
                boot_median_last_gt_first = tail(med, 1) > med[1],
                p_boot_nondecreasing_and_last_gt_first = mean(monotone_boot & first_last),
                rule = "smallest G whose paired 95% t CI of acc(G) - acc(Gmax) lies above -delta; Gmax if none")
  write.csv(gtab, file.path(ARGS$out, "tables", "gstar.csv"), row.names = FALSE)
}

# ---------------------------------------------------------------- H2a (E2): GLMM on success
# H2a: finer gates help more when more bands are mixed. Tested as the log2(G) x log2(m)
# interaction in a logistic mixed model of success, with a likelihood-ratio test (LRT) against the
# model without the interaction.
h2a <- list()
if (nrow(e2) && length(unique(e2$m)) > 1 && length(unique(e2$G)) > 1) {
  ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
  fw <- fit_warnings(glmer(success ~ log2G * log2m + (1 | seed), data = e2, family = binomial,
                           control = ctrl))
  fw0 <- fit_warnings(glmer(success ~ log2G + log2m + (1 | seed), data = e2, family = binomial,
                            control = ctrl))
  if (!is.null(fw$fit) && !is.null(fw0$fit)) {
    est <- fixef(fw$fit)[["log2G:log2m"]]
    pc <- profile_ci(fw$fit, "log2G:log2m")
    lrt <- anova(fw0$fit, fw$fit)
    p <- lrt[["Pr(>Chisq)"]][2]
    add_test("H2a", "H2a: G* increases with m (log2G x log2m interaction > 0)", "confirmatory",
             "glmer(success ~ log2G * log2m + (1|seed), binomial); LRT for the interaction",
             n = nrow(e2), estimate = est, ci = pc$ci, p = p,
             note = paste0("CI: ", pc$type, ". Success = macro acc >= 0.90 (bimodality switch). ",
                           singular_note(fw)),
             extra = list(coefficients = as.list(fixef(fw$fit)), success_rate = mean(e2$success)))
  } else {
    absent("H2a", "H2a: G* increases with m", paste("glmer failed:", singular_note(fw)))
  }
  # secondary: the original design's LMM on run-level logit accuracy (before the success switch)
  fl <- fit_warnings(lmer(logit_acc ~ log2G * log2m + (1 | seed), data = e2, REML = FALSE))
  fl0 <- fit_warnings(lmer(logit_acc ~ log2G + log2m + (1 | seed), data = e2, REML = FALSE))
  if (!is.null(fl$fit) && !is.null(fl0$fit)) {
    pc <- profile_ci(fl$fit, "log2G:log2m")
    add_test("H2a_lmm_logit_acc", "H2a (spec's original model)", "secondary",
             "lmer(logit acc ~ log2G * log2m + (1|seed)), ML; LRT for the interaction",
             n = nrow(e2), estimate = fixef(fl$fit)[["log2G:log2m"]], ci = pc$ci,
             p = anova(fl0$fit, fl$fit)[["Pr(>Chisq)"]][2],
             note = paste0("CI: ", pc$type, ". ", singular_note(fl)))
  }
  # secondary: hardware sensitivity (DEV-10)
  cl <- unique(na.omit(e2$cluster[e2$cluster != ""]))
  if (length(cl) > 1) {
    fc <- fit_warnings(glmer(success ~ log2G * log2m + cluster + (1 | seed), data = e2,
                             family = binomial, control = ctrl))
    if (!is.null(fc$fit)) {
      pc <- profile_ci(fc$fit, "log2G:log2m")
      add_test("H2a_cluster", "H2a with a cluster fixed effect (DEV-10 sensitivity)", "secondary",
               "glmer(success ~ log2G * log2m + cluster + (1|seed), binomial)", n = nrow(e2),
               estimate = fixef(fc$fit)[["log2G:log2m"]], ci = pc$ci,
               note = paste0("CI: ", pc$type, ". ", singular_note(fc)),
               extra = list(cluster_coefficients = as.list(fixef(fc$fit)[grep("^cluster", names(fixef(fc$fit)))])))
    }
  } else {
    add_test("H2a_cluster", "H2a with a cluster fixed effect (DEV-10 sensitivity)", "secondary",
             "not run", note = sprintf("%d cluster(s) in E2", length(cl)))
  }
} else {
  absent("H2a", "H2a: G* increases with m", "E2 needs >= 2 levels of G and of m")
}

# ---------------------------------------------------------------- H2b (E2-ctrl; DEV-14, DEV-15)
# Seed pairs acc(G=1) - acc(G=32), each pair on one GPU type. A100 set (DEV-14): seeds 0-3 from
# E2ctrl (H100), seeds 4-7 from E2ctrla100 (A100). H100 set (DEV-15): E2ctrl seeds 0-7. A seed counts
# if both of its runs exist (failed runs count).
H2B_G <- c(1, 32)
h2b_hyp <- "H2b: between-sequence mixture, G=1 within delta of Gmax"
h2b_sets <- list(
  a100 = list(runs = rbind(runs[runs$exp == "E2ctrl" & runs$seed %in% 0:3, ],
                           runs[runs$exp == "E2ctrla100" & runs$seed %in% 4:7, ]),
              label = "DEV-14: 0-3 H100, 4-7 A100"),
  h100 = list(runs = runs[runs$exp == "E2ctrl", ], label = "DEV-15: 0-7 H100"))
h2b_pairs <- function(set, seeds = NULL) {  # seeds: restrict to these (DEV-15: frozen at the cutoff)
  x <- set$runs[set$runs$G %in% H2B_G, ]
  if (!is.null(seeds)) x <- x[x$seed %in% seeds, ]
  d <- paired(x[x$G == H2B_G[1], ], x[x$G == H2B_G[2], ])
  seeds <- as.integer(names(d))
  list(d = d, seeds = seeds, runs = x, hw = with(x[x$G == H2B_G[1], ], setNames(hw, seed))[names(d)],
       what = sprintf("E2-ctrl m=4: acc(G=1) - acc(G=%d); seeds %s (%s)", H2B_G[2],
                      paste(seeds, collapse = ","), set$label))
}
h2b_report <- function(id, r, hyp, tier, tag) {
  if (length(r$d) >= MIN_SEEDS) {
    invisible(tost_test(id, hyp, r$d, r$what, tier))
    TESTS[[id]]$seeds <<- as.list(r$seeds)
  } else {
    add_test(id, hyp, tier, "not run", n = length(r$d),
             note = sprintf("%s: %d complete seed pairs (minimum %d): not evaluated. %s",
                            tag, length(r$d), MIN_SEEDS, r$what),
             extra = list(seeds = as.list(r$seeds)))
  }
}
h2b_a100 <- h2b_pairs(h2b_sets$a100)
if (is.null(DEV15)) {
  h2b_report("H2b", h2b_a100, h2b_hyp, "confirmatory", "DEV-14")
  h2b_seeds <- h2b_a100$seeds
} else {
  h2b_r <- list(a100 = h2b_a100, h100 = h2b_pairs(h2b_sets$h100))  # complete seeds now
  for (src in names(h2b_r)) dev15_seed_check("h2b", src, h2b_r[[src]]$seeds)
  dev15_one_model("H2b (H100 set)", h2b_r$h100$runs)
  prim <- DEV15$h2b$primary
  h2b_seeds <- integer(0)
  if (prim == "none") {
    add_test("H2b", h2b_hyp, "confirmatory", "not run", n = 0,
             note = paste0("DEV-15: ", DEV15$h2b$branch, ": not evaluated"))
  } else {
    h2b_seeds <- cut_seeds$h2b[[prim]]
    h2b_report("H2b", h2b_pairs(h2b_sets[[prim]], h2b_seeds), h2b_hyp, "confirmatory",
               paste0("DEV-15 (", DEV15$h2b$branch, ")"))
    later <- setdiff(h2b_r[[prim]]$seeds, h2b_seeds)
    allseeds_hyp <- sprintf("H2b all-seeds sensitivity (DEV-15, %s set): seeds completed after the cutoff added",
                            toupper(prim))
    if (length(later)) {
      h2b_report("H2b_allseeds", h2b_r[[prim]], allseeds_hyp, "secondary", "DEV-15 all-seeds")
    } else {
      add_test("H2b_allseeds", allseeds_hyp, "secondary", "not run", n = length(h2b_r[[prim]]$seeds),
               note = "no seed of the primary set completed after the cutoff: identical to H2b")
    }
  }
  for (src in setdiff(names(h2b_r), prim))
    h2b_report(paste0("H2b_rep_", src), h2b_r[[src]],
               sprintf("H2b replication (DEV-15, %s set): G=1 within delta of Gmax", toupper(src)),
               "secondary", "DEV-15 replication")
  DEV15$h2b <- c(DEV15$h2b, list(seeds = as.list(h2b_seeds),
                                 cutoff_seeds = lapply(cut_seeds$h2b, as.list),
                                 complete_seeds_now = lapply(h2b_r, function(r) as.list(r$seeds)),
                                 clusters_h100 = dev15_clusters(h2b_r$h100$runs)))
}
# H2b_gpu and the dev14 record: always the DEV-14 set (the only one with both GPU types)
d_h2b <- h2b_a100$d
h2b_hw <- h2b_a100$hw
# secondary (DEV-14): the H2b differences with GPU type as a covariate
h2b_gpu_hyp <- "H2b sensitivity: GPU type as a covariate (DEV-14)"
if (length(d_h2b) >= MIN_SEEDS && length(unique(h2b_hw)) == 2 && all(table(h2b_hw) >= 2)) {
  gpu <- factor(h2b_hw, levels = c("H100", "A100"))
  f_sum <- lm(d_h2b ~ gpu, contrasts = list(gpu = "contr.sum"))  # intercept = GPU-balanced mean
  f_trt <- lm(d_h2b ~ gpu)                                       # gpuA100 = A100 - H100
  cs <- summary(f_sum)$coefficients; ct <- summary(f_trt)$coefficients; df <- f_sum$df.residual
  m0 <- cs["(Intercept)", "Estimate"]; se0 <- cs["(Intercept)", "Std. Error"]
  p_lo <- pt((m0 + DELTA) / se0, df, lower.tail = FALSE); p_hi <- pt((m0 - DELTA) / se0, df)
  ci_d <- confint(f_trt)["gpuA100", ]
  add_test("H2b_gpu", h2b_gpu_hyp, "secondary",
           sprintf("lm(d ~ gpu) on the H2b seed pairs; estimate = GPU-balanced mean (sum coding), TOST at delta = %g", DELTA),
           n = length(d_h2b), estimate = m0, ci = as.numeric(confint(f_sum)["(Intercept)", ]),
           p = max(p_lo, p_hi), pass = max(p_lo, p_hi) < ALPHA,
           note = sprintf("%d H100 + %d A100 seed pairs; gpu_diff = mean d (A100) - mean d (H100)",
                          sum(gpu == "H100"), sum(gpu == "A100")),
           extra = list(gpu_diff = ct["gpuA100", "Estimate"], gpu_diff_ci_lo = ci_d[[1]],
                        gpu_diff_ci_hi = ci_d[[2]], gpu_diff_p = ct["gpuA100", "Pr(>|t|)"]))
} else {
  add_test("H2b_gpu", h2b_gpu_hyp, "secondary", "not run",
           note = "needs H2b evaluated and >= 2 seed pairs on each GPU type")
}

# ---------------------------------------------------------------- H3 (DEV-14, DEV-15)
# E3 (H=4) against the H=1 cells at matched H*G, both on one GPU type. A100 set (DEV-14): E3a100 vs
# E2a100 (Narval). H100 set (DEV-15): E3 vs E2 (the registered test). A seed counts if all 12 of its
# runs exist (6 E3 + 6 E2 cells; failed runs count).
H3_E3_CELLS <- expand.grid(G = c(1, 2, 4), m = c(4, 8))
H3_H1_CELLS <- expand.grid(G = c(4, 8, 16), m = c(4, 8))
has_cells <- function(d, cells) all(paste(cells$G, cells$m) %in% paste(d$G, d$m))
h3_hyp <- "H3a: heads substitute for within-head granularity (intersection-union)"
h3_sets <- list(
  a100 = list(e3 = runs[runs$exp == "E3a100", ],
              h1 = runs[runs$exp == "E2a100" & runs$H == 1 & runs$mixture == "within", ],
              label = "E3a100 vs E2a100 (A100, DEV-14)", runs12 = "E3a100 + E2a100"),
  h100 = list(e3 = runs[runs$exp == "E3", ],
              h1 = runs[runs$exp == "E2" & runs$H == 1 & runs$mixture == "within", ],
              label = "E3 vs E2 (H100, DEV-15)", runs12 = "E3 + E2"))
h3_complete <- function(set) Filter(function(s) has_cells(set$e3[set$e3$seed == s, ], H3_E3_CELLS) &&
                                      has_cells(set$h1[set$h1$seed == s, ], H3_H1_CELLS),
                                    sort(unique(set$e3$seed)))
# H3 on one set: tests <id>_TOST_HG<hg>, <id>_LRT and <id> (pre = hypothesis prefix of a replication)
h3_run <- function(id, set, seeds, tier = "confirmatory", pre = "", tag = "DEV-14") {
  e3 <- set$e3[set$e3$seed %in% seeds, ]
  if (length(seeds) < MIN_SEEDS) {
    add_test(id, paste0(pre, h3_hyp), tier, "not run", n = length(seeds),
             note = sprintf("%s: %d seeds with all 12 %s runs (minimum %d): not evaluated",
                            tag, length(seeds), set$runs12, MIN_SEEDS),
             extra = list(seeds = as.list(seeds)))
    return(invisible(NULL))
  }
  e3$HG <- e3$H * e3$G
  h1c <- set$h1[set$h1$seed %in% seeds & set$h1$m %in% unique(e3$m) & set$h1$G %in% unique(e3$HG), ]
  h1c$HG <- h1c$H * h1c$G
  dat <- rbind(e3, h1c)
  dat$fHG <- factor(dat$HG); dat$fm <- factor(dat$m); dat$fH <- factor(dat$H)
  hgs <- sort(intersect(unique(e3$HG), unique(h1c$HG)))
  ps <- c()
  for (hg in hgs) {
    d <- paired(e3[e3$HG == hg, ], h1c[h1c$HG == hg, ], by = c("seed", "m"))
    r <- tost_test(sprintf("%s_TOST_HG%d", id, hg), paste0(pre, "H3a: H=4 equivalent to H=1 at matched H*G"),
                   d, sprintf("acc(H=4, G=%d) - acc(H=1, G=%d), paired by seed (mean over m)",
                              hg / 4, hg), tier)
    ps <- c(ps, r$p)
  }
  fw1 <- fit_warnings(lmer(logit_acc ~ fHG * fm + (1 | seed), data = dat, REML = FALSE))
  fw2 <- fit_warnings(lmer(logit_acc ~ fHG * fm + fH + (1 | seed), data = dat, REML = FALSE))
  lrt_p <- NA; aic <- c(NA, NA)
  if (!is.null(fw1$fit) && !is.null(fw2$fit)) {
    a <- anova(fw1$fit, fw2$fit)
    lrt_p <- a[["Pr(>Chisq)"]][2]; aic <- a$AIC
    add_test(paste0(id, "_LRT"), paste0(pre, "H3: does H improve on f(log2(H*G))?"), tier,
             "lmer(logit acc ~ factor(HG) * factor(m) [+ factor(H)] + (1|seed)), ML; LRT, AIC",
             n = nrow(dat), estimate = fixef(fw2$fit)[["fH4"]], p = lrt_p,
             note = paste("part of the H3 decision (alpha unadjusted); estimate = H=4 effect on logit acc.",
                          singular_note(fw2)),
             extra = list(aic_without_H = aic[1], aic_with_H = aic[2]))
  }
  iut_p <- if (length(ps) == length(hgs) && length(hgs)) max(ps) else NA
  add_test(id, paste0(pre, h3_hyp),
           tier, "IUT: max of the TOST p-values at every matched H*G", n = length(seeds),
           p = iut_p, note = sprintf("%s, %d seeds (%s); matched H*G: %s; LRT p = %s", set$label,
                                     length(seeds), paste(seeds, collapse = ","),
                                     paste(hgs, collapse = ", "), format(lrt_p, digits = 3)),
           extra = list(lrt_p = lrt_p, matched_HG = hgs, seeds = as.list(seeds)))
}
h3_a100_seeds <- h3_complete(h3_sets$a100)
if (is.null(DEV15)) {
  h3_run("H3", h3_sets$a100, h3_a100_seeds)
  h3_seeds <- h3_a100_seeds
} else {
  h3_s <- list(a100 = h3_a100_seeds, h100 = h3_complete(h3_sets$h100))  # complete seeds now
  for (src in names(h3_s)) dev15_seed_check("h3", src, h3_s[[src]])
  dev15_one_model("H3 (H100 set)", rbind(h3_sets$h100$e3, h3_sets$h100$h1))
  prim <- DEV15$h3$primary
  h3_seeds <- integer(0)
  if (prim == "none") {
    add_test("H3", h3_hyp, "confirmatory", "not run", n = 0,
             note = paste0("DEV-15: ", DEV15$h3$branch, ": not evaluated"))
  } else {
    h3_seeds <- cut_seeds$h3[[prim]]
    h3_run("H3", h3_sets[[prim]], h3_seeds, tag = paste0("DEV-15 (", DEV15$h3$branch, ")"))
    later <- setdiff(h3_s[[prim]], h3_seeds)
    pre <- sprintf("All-seeds sensitivity (DEV-15, %s set; seeds completed after the cutoff added): ",
                   toupper(prim))
    if (length(later)) {
      h3_run("H3_allseeds", h3_sets[[prim]], h3_s[[prim]], tier = "secondary", pre = pre,
             tag = "DEV-15 all-seeds")
    } else {
      add_test("H3_allseeds", paste0(pre, h3_hyp), "secondary", "not run", n = length(h3_s[[prim]]),
               note = "no seed of the primary set completed after the cutoff: identical to H3")
    }
  }
  for (src in setdiff(names(h3_s), prim))
    h3_run(paste0("H3_rep_", src), h3_sets[[src]], h3_s[[src]], tier = "secondary",
           pre = sprintf("Replication (DEV-15, %s set): ", toupper(src)), tag = "DEV-15 replication")
  DEV15$h3 <- c(DEV15$h3, list(seeds = as.list(h3_seeds), cutoff_seeds = lapply(cut_seeds$h3, as.list),
                               complete_seeds_now = lapply(h3_s, as.list),
                               clusters_h100 = dev15_clusters(rbind(h3_sets$h100$e3, h3_sets$h100$h1))))
}

# ---------------------------------------------------------------- exploratory: cross-hardware (DEV-14)
# Same configs and seeds on A100 (Narval) and H100 (Fir): acc(A100) - acc(H100) per (seed, cell),
# averaged within seed (n = seeds). TOST at delta as a description only.
xhw_cmp <- list(
  XHW_E2 = list(a = runs[runs$exp == "E2a100", ], by = c("seed", "G", "m"),
                h = e2[e2$G %in% H3_H1_CELLS$G & e2$m %in% H3_H1_CELLS$m, ],
                what = "E2a100 vs E2 (H=1, G {4,8,16}, m {4,8})"),
  XHW_E2ctrl_G1 = list(a = runs[runs$exp == "E2ctrla100" & runs$G == 1, ], by = "seed",
                       h = runs[runs$exp == "E2ctrl" & runs$G == 1 & runs$seed %in% 4:7, ],
                       what = "E2ctrla100 vs E2ctrl, G=1, seeds 4-7"))
xhw_rows <- list()
for (id in names(xhw_cmp)) {
  x <- xhw_cmp[[id]]
  hyp <- sprintf("Cross-hardware replication (DEV-14): %s", x$what)
  key <- c("seed", "G", "m")
  mm <- merge(x$a[c(key, "acc", "success")], x$h[c(key, "acc", "success")], by = key,
              suffixes = c("_a100", "_h100"))
  if (nrow(mm) < 2) { add_test(id, hyp, "exploratory", "not run", note = "fewer than 2 pairs"); next }
  agree <- mean(mm$success_a100 == mm$success_h100)
  tost_test(id, hyp, paired(x$a, x$h, by = x$by),
            sprintf("acc(A100) - acc(H100), paired by %s%s; %d run pairs, success agreement %.3f",
                    paste(x$by, collapse = "/"), if (length(x$by) > 1) ", mean within seed" else "",
                    nrow(mm), agree), tier = "exploratory")
  for (cell in split(mm, mm[c("G", "m")], drop = TRUE))
    xhw_rows[[length(xhw_rows) + 1]] <- data.frame(
      comparison = id, G = cell$G[1], m = cell$m[1], n = nrow(cell),
      acc_a100 = mean(cell$acc_a100), acc_h100 = mean(cell$acc_h100),
      diff = mean(cell$acc_a100 - cell$acc_h100),
      success_a100 = mean(cell$success_a100), success_h100 = mean(cell$success_h100),
      success_agreement = mean(cell$success_a100 == cell$success_h100))
}
if (length(xhw_rows)) write.csv(do.call(rbind, xhw_rows), file.path(ARGS$out, "tables", "cross_hardware.csv"),
                                row.names = FALSE)

# ---------------------------------------------------------------- H5 (ablation)
# H5: the long-lived gate groups carry the long-lag memory. Per run, the accuracy drop on its
# longest band when the 20 % longest-lived groups are switched off is compared with the drop for a
# random 20 % and for the shortest-lived 20 %.
h5_runs <- NULL
if (file.exists(ARGS$ablation)) {
  ab <- read.csv(ARGS$ablation, stringsAsFactors = FALSE)
  need <- c("run_id", "condition", "band_id", "acc_ablated", "acc_baseline")
  if (length(setdiff(need, names(ab)))) stop("ablation.csv lacks: ", paste(setdiff(need, names(ab)), collapse = ", "))
  if (!all(ab$condition %in% c("long", "random", "short"))) stop("ablation conditions: long, random, short")
  ab$drop <- ab$acc_baseline - ab$acc_ablated
  h5_runs <- do.call(rbind, lapply(split(ab, ab$run_id), function(d) {
    lb <- max(d$band_id)  # the run's longest band
    get <- function(c) { x <- d$drop[d$condition == c & d$band_id == lb]; if (length(x) == 1) x else NA }
    data.frame(run_id = d$run_id[1], long_band = lb, drop_long = get("long"),
               drop_random = get("random"), drop_short = get("short"))
  }))
  h5_runs <- merge(h5_runs, runs[c("run_id", "G", "m", "seed")], by = "run_id", all.x = TRUE)
  h5_runs$diff_vs_random <- h5_runs$drop_long - h5_runs$drop_random
  h5_runs$diff_vs_short <- h5_runs$drop_long - h5_runs$drop_short
  write.csv(h5_runs, file.path(ARGS$out, "tables", "h5_drops.csv"), row.names = FALSE)
  for (cmp in c("random", "short")) {
    d <- h5_runs[[paste0("diff_vs_", cmp)]]; d <- d[!is.na(d)]
    id <- paste0("H5_long_vs_", cmp)
    if (length(d) < 2) { absent(id, "H5", "fewer than 2 runs"); next }
    wt <- suppressWarnings(wilcox.test(d, mu = 0, exact = FALSE))
    add_test(id, sprintf("H5: ablating the longest 20%% drops long-band acc more than the %s 20%%", cmp),
             "confirmatory", "paired drop difference; bootstrap 95% CI over runs + Wilcoxon signed-rank",
             n = length(d), estimate = mean(d), ci_boot = boot_mean_ci(d), p = wt$p.value,
             note = sprintf("long band per run (b%s); %d runs (spec: 32)",
                            paste(unique(h5_runs$long_band), collapse = "/"), length(d)),
             extra = list(median = median(d)))
  }
} else {
  absent("H5_long_vs_random", "H5", paste(ARGS$ablation, "not found"))
  absent("H5_long_vs_short", "H5", paste(ARGS$ablation, "not found"))
}

# ---------------------------------------------------------------- Holm over the 8 confirmatory tests
# Adjust the 8 p-values together, then set each test's final pass: the adjusted p must be below
# alpha, and the estimate or CI must also point the way the hypothesis says.
holm_p <- sapply(HOLM_FAMILY, function(id) if (is.null(TESTS[[id]])) NA else TESTS[[id]]$p)
holm_adj <- p.adjust(holm_p, method = "holm", n = length(HOLM_FAMILY))
for (id in HOLM_FAMILY) if (!is.null(TESTS[[id]])) {
  t <- TESTS[[id]]; t$p_holm <- holm_adj[[id]]
  ok <- !is.na(t$p_holm) && t$p_holm < ALPHA
  t$pass <- if (is.na(t$p_holm)) NA else switch(sub("_.*", "", id),
    H1 = ok && t$ci_lo > -DELTA,
    H2a = ok && t$estimate > 0 && t$ci_lo > 0,
    H5 = ok && t$estimate > 0 && !is.na(t$ci_boot_lo) && t$ci_boot_lo > 0,
    ok)
  TESTS[[id]] <- t
}

# ---------------------------------------------------------------- exploratory: time to learn
# How many steps until a band leaves chance, as a survival analysis: the "event" is leaving chance,
# and a band that never does is censored at the step budget. Cox models give the effect of
# doubling G; Kaplan-Meier gives the median time per cell.
ttl <- list()
e2_long <- merge(long[long$exp == "E2" & long$H == 1 & long$mixture == "within",
                      c("run_id", "G", "m", "seed", "band_id", "steps", "steps_to_leave_chance_band")],
                 runs[c("run_id")], by = "run_id")
if (nrow(e2_long)) {
  e2_long$learned <- as.integer(!is.na(e2_long$steps_to_leave_chance_band))
  e2_long$time <- ifelse(e2_long$learned == 1, e2_long$steps_to_leave_chance_band, e2_long$steps)
  e2_long$log2G <- log2(e2_long$G)
  cox_fit <- function(id, d, label, robust) {
    if (sum(d$learned) == 0 || length(unique(d$G)) < 2) {
      return(add_test(id, "time-to-learn vs G", "exploratory", "not run", note = paste(label, ": no events or one G")))
    }
    f <- if (robust) Surv(time, learned) ~ log2G + strata(seed) + cluster(run_id)
         else Surv(time, learned) ~ log2G + strata(seed)
    fw <- fit_warnings(coxph(f, data = d))
    if (is.null(fw$fit)) return(add_test(id, "time-to-learn vs G", "exploratory", "not run", note = singular_note(fw)))
    s <- summary(fw$fit)
    add_test(id, "time-to-learn vs G (hazard ratio per doubling of G)", "exploratory",
             paste0("coxph(Surv(time, learned) ~ log2G + strata(seed)", if (robust) " + cluster(run_id)" else "", ")"),
             n = nrow(d), estimate = s$conf.int[1, "exp(coef)"],
             ci = as.numeric(s$conf.int[1, c("lower .95", "upper .95")]),
             p = s$coefficients[1, ncol(s$coefficients)],
             note = paste0(label, "; events ", sum(d$learned), "; censored at the step budget. ",
                           paste(fw$warnings, collapse = "; ")))
  }
  cox_fit("TTL_cox_all", e2_long, "E2, all run x band rows", TRUE)
  for (m in sort(unique(e2_long$m))) cox_fit(sprintf("TTL_cox_m%d", m), e2_long[e2_long$m == m, ],
                                              sprintf("E2 m=%d, all bands", m), m > 1)
  for (b in sort(unique(e2_long$band_id))) cox_fit(sprintf("TTL_cox_b%d", b), e2_long[e2_long$band_id == b, ],
                                                    sprintf("E2 band b%d, pooled over m", b), FALSE)
  km_median <- function(d) {
    tab <- summary(survfit(Surv(time, learned) ~ 1, data = d))$table
    c(n = nrow(d), events = sum(d$learned), median = unname(tab["median"]))
  }
  km_gm <- do.call(rbind, lapply(split(e2_long, e2_long[c("G", "m")], drop = TRUE), function(d)
    data.frame(G = d$G[1], m = d$m[1], band_id = "all", t(km_median(d)))))
  km_gmb <- do.call(rbind, lapply(split(e2_long, e2_long[c("G", "m", "band_id")], drop = TRUE), function(d)
    data.frame(G = d$G[1], m = d$m[1], band_id = as.character(d$band_id[1]), t(km_median(d)))))
  km <- rbind(km_gm, km_gmb)
  km <- km[order(km$m, km$G, km$band_id), ]
  write.csv(km, file.path(ARGS$out, "tables", "time_to_learn_median.csv"), row.names = FALSE)
  ttl <- list(table = km, note = "Kaplan-Meier median steps to leave chance (val acc > 5/256); NA = not reached (> 50 % censored at the budget)")
}

# ---------------------------------------------------------------- verdicts
# One verdict per hypothesis, from its tests' pass flags and the rule quoted in `rule`
# (prereg.md section 2).
tv <- function(id) TESTS[[id]]
pass_of <- function(id) if (is.null(tv(id))) NA else tv(id)$pass
verdicts <- list()
h1p <- sapply(c("H1_b0", "H1_b7", "H1_b3"), pass_of)
verdicts$H1 <- list(verdict = if (any(is.na(h1p))) "not evaluable" else
                      c("rejected", "rejected", "partial", "confirmed")[sum(h1p) + 1],
                    rule = "confirmed if in all three bands the 95% CI of acc(G=1) - acc(Gmax) lies above -delta (and Holm p < alpha); partial if 2 of 3",
                    detail = as.list(h1p))
h2a_pass <- pass_of("H2a")
gs_ok <- if (length(gstar)) gstar$boot_median_nondecreasing && gstar$boot_median_last_gt_first else NA
verdicts$H2a <- list(verdict = if (is.na(h2a_pass) || is.na(gs_ok)) "not evaluable" else
                       if (h2a_pass && gs_ok) "confirmed" else "not confirmed",
                     rule = "interaction > 0 with CI excluding 0 (Holm) and bootstrap G*(m) non-decreasing with G*(max m) > G*(min m)",
                     interaction_pass = h2a_pass, gstar_pattern = gs_ok)
verdicts$H2b <- list(verdict = if (is.na(pass_of("H2b"))) "not evaluable" else
                       if (pass_of("H2b")) "confirmed" else "not confirmed",
                     rule = "equivalence (TOST, Holm)", n_seeds = length(h2b_seeds),
                     seeds = as.list(h2b_seeds))
lrt_p <- if (is.null(tv("H3"))) NA else tv("H3")$lrt_p
h3p <- pass_of("H3")
verdicts$H3 <- list(verdict = if (is.na(h3p) || is.na(lrt_p)) "not evaluable" else
                      if (lrt_p < ALPHA) "H3b supported (H matters)" else
                      if (h3p) "H3a supported (substitution)" else "inconclusive",
                    rule = "H3a if the LRT finds no H effect and all TOSTs pass (IUT, Holm); H3b if the LRT finds an H effect; a non-significant LRT alone is inconclusive",
                    lrt_p = lrt_p, iut_pass = h3p, n_seeds = length(h3_seeds),
                    seeds = as.list(h3_seeds))
if (!is.null(DEV15)) for (h in c("H2b", "H3")) {
  verdicts[[h]]$dev15_primary <- DEV15[[tolower(h)]]$primary
  verdicts[[h]]$dev15_branch <- DEV15[[tolower(h)]]$branch
}
verdicts$H4 <- list(verdict = "exploratory (not tested here)",
                    rule = "BIC-selected GMM k within +-1 of m in Gmax runs; computed by analysis/figures.py (h4_gmm.json)")
h5p <- sapply(c("H5_long_vs_random", "H5_long_vs_short"), pass_of)
verdicts$H5 <- list(verdict = if (any(is.na(h5p))) "not evaluable" else
                      if (all(h5p)) "confirmed" else "not confirmed",
                    rule = "paired drop difference > 0 with CI excluding 0 for both comparisons (Holm)",
                    detail = as.list(h5p))
vt <- do.call(rbind, lapply(names(verdicts), function(h) data.frame(hypothesis = h, verdict = verdicts[[h]]$verdict,
                                                                     rule = verdicts[[h]]$rule)))
write.csv(vt, file.path(ARGS$out, "tables", "verdicts.csv"), row.names = FALSE)

# ---------------------------------------------------------------- write
# tables/tests.csv (one row per test) and results.json (everything: settings, verdicts, tests, G*,
# time-to-learn, descriptives, and the R and package versions used).
flat_cols <- c("id", "hypothesis", "tier", "holm", "method", "n", "estimate", "ci_lo", "ci_hi",
               "ci_boot_lo", "ci_boot_hi", "p", "p_holm", "pass", "note")
tt <- do.call(rbind, lapply(TESTS, function(t) as.data.frame(lapply(t[flat_cols], function(v) if (is.null(v)) NA else v),
                                                            stringsAsFactors = FALSE)))
tier_order <- match(tt$tier, c("confirmatory", "secondary", "exploratory"))
tt <- tt[order(tier_order, !tt$holm), ]
write.csv(tt, file.path(ARGS$out, "tables", "tests.csv"), row.names = FALSE)

result <- list(
  meta = list(runs_csv = normalizePath(ARGS$runs), ablation_csv = ARGS$ablation,
              n_runs = nrow(runs), n_failed = sum(runs$failed), n_acc_imputed = sum(runs$acc_imputed),
              delta = DELTA, alpha = ALPHA, bootstrap_reps = B, bootstrap_seed = BOOT_SEED,
              success_acc = SUCCESS_ACC, learned_acc = LEARNED_ACC, holm_family = HOLM_FAMILY,
              R = R.version.string,
              packages = lapply(c(lme4 = "lme4", survival = "survival", boot = "boot", jsonlite = "jsonlite"),
                                function(p) as.character(packageVersion(p)))),
  verdicts = verdicts,
  tests = unname(TESTS),
  G_star = gstar,
  dev14 = list(min_seeds = MIN_SEEDS, h2b_seeds = as.list(h2b_a100$seeds),
               h2b_hardware = as.list(unname(h2b_hw)), h3_seeds = as.list(h3_a100_seeds)),
  time_to_learn = ttl,
  descriptives = list(cells = desc)
)
if (!is.null(DEV15)) result$dev15 <- c(DEV15, list(rule = paste(
  "per test: H100 if all 52 H100 runs existed at the cutoff; else A100 if >= 6 complete seeds;",
  "else H100 if >= 6 complete seeds; else not evaluated. The primary uses the seeds complete at the cutoff;",
  "later seeds: secondary all-seeds sensitivity. The other set(s): secondary replication.")))
write_json(result, file.path(ARGS$out, "results.json"), auto_unbox = TRUE, pretty = TRUE,
           na = "null", digits = NA, null = "null")
cat(sprintf("%d runs (%d failed); %d tests -> %s\n", nrow(runs), sum(runs$failed), length(TESTS),
            file.path(ARGS$out, "results.json")))
for (h in names(verdicts)) cat(sprintf("  %-4s %s\n", h, verdicts[[h]]$verdict))
