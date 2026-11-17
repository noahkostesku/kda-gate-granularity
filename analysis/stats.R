#!/usr/bin/env Rscript
# Every test and verdict the paper reports, H1 to H5 with the Holm correction, the A100
# replications, the time-to-learn models and the uncued comparison
# Run it alone or through python analysis/reproduce.py
# Writes <out>/results.json and four tables in <out>/tables
# One run is one data point and runs that share a seed are compared as pairs

# mixed models, Cox models, bootstrap and JSON
for (p in c("lme4", "survival", "boot", "jsonlite")) suppressPackageStartupMessages(library(p, character.only = TRUE))

# ---------------
CHANCE <- 1 / 256    # accuracy of guessing among 256 possible values
SUCCESS_ACC <- 0.90  # a run succeeds at 90 % macro accuracy or more
LEARNED_ACC <- 0.50  # a band counts as learned at 50 % accuracy or more
DELTA <- 0.0425      # registered margin, a difference under 4.25 accuracy points counts as none
ALPHA <- 0.05        # significance level
BOOT_SEED <- 4451L   # seed of every bootstrap, so the intervals are reproducible
# the 8 confirmatory tests that share the Holm correction
HOLM_FAMILY <- c("H1_b0", "H1_b7", "H1_b3", "H2a", "H2b", "H3", "H5_long_vs_random", "H5_long_vs_short")

# ---------------
# args, given as --key value pairs
argv <- commandArgs(trailingOnly = TRUE)
defaults <- list(runs = "results/final/runs.csv", ablation = "results/final/ablation.csv", dev15 = "results/dev15_cutoff.json", out = "analysis/out", boot = "10000")
# odd positions of argv are the --keys and even positions their values
ARGS <- modifyList(defaults, as.list(setNames(argv[c(FALSE, TRUE)], sub("^--", "", argv[c(TRUE, FALSE)]))))
B <- as.integer(ARGS$boot)  # number of bootstrap resamples
dir.create(file.path(ARGS$out, "tables"), recursive = TRUE, showWarnings = FALSE)

# ---------------
# data, read as one row per run and band, then collapsed to one row per run
long <- read.csv(ARGS$runs, stringsAsFactors = FALSE)
long$failed <- as.logical(long$failed)
long$acc <- ifelse(is.na(long$test_acc), CHANCE, long$test_acc)  # a missing accuracy counts as chance
runs <- do.call(rbind, lapply(split(long, long$run_id), function(d) {
  d <- d[order(d$band_id), ]
  data.frame(run_id = d$run_id[1], exp = d$exp[1], H = d$H[1], d_k = d$d_k[1], G = d$G[1],
             m = d$m[1], mixture = d$mixture[1], key_cue = d$key_cue[1], lr = d$lr[1],
             seed = d$seed[1], failed = d$failed[1], bands = paste(d$band_id, collapse = "-"),
             acc = mean(d$acc),  # macro accuracy, the mean over the bands of the run
             min_band_acc = min(d$acc), n_queries = sum(d$n_queries),
             acc_imputed = any(is.na(d$test_acc)), stringsAsFactors = FALSE)
}))
rownames(runs) <- NULL
runs$success <- as.integer(!runs$failed & runs$acc >= SUCCESS_ACC)  # the primary yes or no outcome
runs$all_learned <- as.integer(!runs$failed & runs$min_band_acc >= LEARNED_ACC)  # 1 if every band was learned
eps <- 0.5 / runs$n_queries  # half a query, keeps the next line finite at an accuracy of 0 or 1
runs$logit_acc <- qlogis(pmin(pmax(runs$acc, eps), 1 - eps))  # accuracy as log-odds, for the linear mixed models
runs$log2G <- log2(runs$G)  # one unit is one doubling of G
runs$log2m <- log2(runs$m)
e1 <- runs[runs$exp == "E1", ]
e2 <- runs[runs$exp == "E2" & runs$H == 1 & runs$mixture == "within", ]  # one-head E2 runs, used by most tests

# ---------------
# cutoff record (DEV-15), which runs existed at the cutoff date, from file names only
cut <- fromJSON(ARGS$dev15)
stopifnot(cut$h100_tail_present == 52)  # H100 is primary because all 52 H100 runs existed at the cutoff
h2b_seeds <- as.integer(cut$h2b$h100_complete_seeds)  # the primary tests use the seeds complete at the cutoff
h3_seeds <- as.integer(cut$h3$h100_complete_seeds)

# ---------------
# descriptives per cell, where a cell is one experimental setting
CELL <- c("exp", "H", "d_k", "G", "m", "bands", "mixture", "key_cue", "lr")
describe <- function(x) c(n = length(x), mean = mean(x), sd = sd(x), median = median(x), min = min(x), max = max(x))
desc <- do.call(rbind, lapply(split(runs, runs[CELL], drop = TRUE), function(d) {
  data.frame(d[1, CELL], t(describe(d$acc)), n_failed = sum(d$failed), success_rate = mean(d$success), all_learned_rate = mean(d$all_learned), row.names = NULL)}))
desc <- desc[do.call(order, desc[CELL]), ]
write.csv(desc, file.path(ARGS$out, "tables", "descriptives_cells.csv"), row.names = FALSE)

# ---------------
# test helpers
tost <- function(d, delta = DELTA, alpha = ALPHA) {  # equivalence test (TOST) on paired differences d
  m <- mean(d)
  s <- sd(d)
  se <- s / sqrt(length(d))  # standard error of the mean difference
  df <- length(d) - 1
  p_lo <- pt((m + delta) / se, df, lower.tail = FALSE)  # one-sided t-test that the mean lies above -delta
  p_hi <- pt((m - delta) / se, df)                      # one-sided t-test that the mean lies below +delta
  ci95 <- m + c(-1, 1) * qt(0.975, df) * se             # the ordinary 95 % confidence interval
  ci_t <- m + c(-1, 1) * qt(1 - alpha, df) * se         # the 90 % interval, TOST passes when it lies inside +-delta
  p <- max(p_lo, p_hi)  # TOST reports the larger of its two one-sided p-values
  list(n = length(d), estimate = m, sd = s, ci95 = ci95, ci_tost = ci_t, p_lower = p_lo, p_upper = p_hi, p = p, pass = p < alpha)
}

noninf <- function(d, delta = DELTA) {  # non-inferiority test on paired differences d
  m <- mean(d)
  s <- sd(d)
  se <- s / sqrt(length(d))
  df <- length(d) - 1
  p <- pt((m + delta) / se, df, lower.tail = FALSE)  # one-sided t-test that the mean lies above -delta
  ci95 <- m + c(-1, 1) * qt(0.975, df) * se          # 95 % confidence interval of the mean difference
  # not worse by more than delta when the whole interval lies above -delta
  list(n = length(d), estimate = m, sd = s, ci95 = ci95, p = p, pass = ci95[1] > -delta)
}

boot_mean_ci <- function(d, seed = BOOT_SEED) {  # bootstrap 95 % interval of the mean of d
  if (sd(d) == 0) return(rep(mean(d), 2))  # all values are equal, so every resample has the same mean
  set.seed(seed)
  bt <- boot(d, function(x, i) mean(x[i]), R = B)  # draw B resamples of d with replacement and take each mean
  as.numeric(boot.ci(bt, conf = 0.95, type = "perc")$percent[4:5])  # the middle 95 % of those means
}

paired <- function(a, b, by = "seed", outcome = "acc") {  # accuracy of cell a minus cell b for each seed
  mm <- merge(a[c(by, outcome)], b[c(by, outcome)], by = by, suffixes = c("_a", "_b"))
  d <- mm[[paste0(outcome, "_a")]] - mm[[paste0(outcome, "_b")]]
  if (identical(by, "seed")) return(setNames(d, mm$seed))
  agg <- tapply(d, mm$seed, mean)  # paired by seed and m, then averaged over m within each seed
  setNames(as.numeric(agg), names(agg))
}

TESTS <- list()  # every test is stored here under its id, all with the same fields
add_test <- function(id, hypothesis, tier, method, n = NA, estimate = NA, ci = c(NA, NA),
                     ci_boot = c(NA, NA), p = NA, pass = NA, note = "", extra = list()) {
  TESTS[[id]] <<- c(list(id = id, hypothesis = hypothesis, tier = tier, holm = id %in% HOLM_FAMILY,
                         method = method, n = n, estimate = estimate, ci_lo = ci[1], ci_hi = ci[2],
                         ci_boot_lo = ci_boot[1], ci_boot_hi = ci_boot[2], p = p, p_holm = NA,
                         pass = pass, note = note), extra)
}

tost_test <- function(id, hypothesis, d, what, tier = "confirmatory") {  # run tost on d and store it
  r <- tost(d)
  add_test(id, hypothesis, tier, sprintf("paired TOST (two one-sided t-tests), delta = %g", DELTA),
           n = r$n, estimate = r$estimate, ci = r$ci95, ci_boot = boot_mean_ci(d), p = r$p,
           pass = r$pass, note = what,
           extra = list(sd_diff = r$sd, ci_tost_lo = r$ci_tost[1], ci_tost_hi = r$ci_tost[2],
                        p_lower = r$p_lower, p_upper = r$p_upper))
  r
}

noninf_test <- function(id, hypothesis, d, what, tier = "confirmatory") {  # run noninf on d and store it
  r <- noninf(d)
  add_test(id, hypothesis, tier, sprintf("paired non-inferiority: 95%% t CI above -delta, one-sided t-test vs -delta = %g", -DELTA),
           n = r$n, estimate = r$estimate, ci = r$ci95, ci_boot = boot_mean_ci(d), p = r$p, pass = r$pass, note = what, extra = list(sd_diff = r$sd))
  r
}

# ---------------
# model helpers
profile_ci <- function(fit, parm) {  # 95 % interval of one mixed-model coefficient, profile likelihood or Wald if that fails
  ci <- tryCatch(suppressMessages(suppressWarnings(confint(fit, parm = parm, method = "profile"))), error = function(e) NULL)
  if (!is.null(ci) && all(is.finite(ci))) return(list(ci = as.numeric(ci), type = "profile"))
  list(ci = as.numeric(suppressMessages(suppressWarnings(confint(fit, parm = parm, method = "Wald")))), type = "Wald (profile failed)")
}

fit_warnings <- function(expr) {  # fit a model and collect its warnings and messages instead of printing them
  msgs <- character()
  val <- withCallingHandlers(expr,
    warning = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning") },
    message = function(m) { msgs <<- c(msgs, trimws(conditionMessage(m))); invokeRestart("muffleMessage") })
  list(fit = val, warnings = unique(msgs))
}
singular_note <- function(fw) {  # those messages as one string, flagging a seed variance estimated at zero
  paste(c(fw$warnings, if (isSingular(fw$fit)) "singular fit"), collapse = "; ")
}

# ---------------
# H1 with one lag band, is G = 1 as good as the largest G  (non-inferiority, bands b0, b7, b3)
h1_sets <- list(H1_b0 = e1[e1$bands == "0", ], H1_b7 = e1[e1$bands == "7", ], H1_b3 = e2[e2$m == 1 & e2$bands == "3", ])
for (id in names(h1_sets)) {
  d <- h1_sets[[id]]
  gmax <- max(d$G)
  noninf_test(id, "H1: at m=1, G=1 non-inferior to Gmax (95% CI of the difference above -delta)", paired(d[d$G == 1, ], d[d$G == gmax, ]),
              sprintf("%s: acc(G=1) - acc(G=%d), %s", sub("H1_", "", id), gmax, if (id == "H1_b3") "E2 m=1" else "E1"))
}

# ---------------
# G*  for each number of bands m, the smallest G that is as good as the largest G  (with a seed bootstrap)
gstar_of <- function(W, glevels) {  # W holds accuracy with one row per seed and one column per G
  gmax <- max(glevels)
  for (g in glevels[glevels < gmax]) if (noninf(W[, as.character(g)] - W[, as.character(gmax)])$pass) return(g)
  gmax  # no smaller G passed, so G* defaults to the largest G
}
glevels <- sort(unique(e2$G))
gmax <- max(glevels)
m_levels <- sort(unique(e2$m))
seeds <- sort(unique(e2$seed))
W <- lapply(setNames(m_levels, m_levels), function(m) {  # one seed by G accuracy matrix for each m
  mat <- matrix(NA_real_, length(seeds), length(glevels), dimnames = list(seeds, as.character(glevels)))
  d <- e2[e2$m == m, ]
  mat[cbind(match(d$seed, seeds), match(d$G, glevels))] <- d$acc
  mat
})
for (m in m_levels) for (g in glevels[glevels < gmax]) {
  dd <- W[[as.character(m)]][, as.character(g)] - W[[as.character(m)]][, as.character(gmax)]
  noninf_test(sprintf("Gstar_m%d_G%d", m, g), "G*: smallest G whose 95% CI of acc(G) - acc(Gmax) lies above -delta", dd, sprintf("E2 m=%d: acc(G=%d) - acc(G=%d)", m, g, gmax))
}
point <- sapply(W, gstar_of, glevels = glevels)  # G* on the actual seeds
set.seed(BOOT_SEED)
# bootstrap, resample the seeds with replacement and recompute G* each time
bt <- boot(seq_along(seeds), function(x, i) sapply(W, function(w) gstar_of(w[i, , drop = FALSE], glevels)), R = B)
bs <- bt$t  # one row per resample and one column per m
colnames(bs) <- names(W)
gstar_rows <- list()
for (j in seq_along(m_levels)) {
  v <- bs[, j]
  gstar_rows[[j]] <- data.frame(m = m_levels[j], G_star = point[j],
                                boot_median = quantile(v, 0.5, type = 1, names = FALSE),
                                ci_lo = quantile(v, 0.025, type = 1, names = FALSE),  # bootstrap 95 % interval of G*
                                ci_hi = quantile(v, 0.975, type = 1, names = FALSE),
                                t(sapply(glevels, function(g) mean(v == g))) |>  # share of resamples landing on each G
                                  as.data.frame() |> setNames(paste0("p_boot_G", glevels)))
}
gtab <- do.call(rbind, gstar_rows)
med <- gtab$boot_median
monotone_boot <- apply(bs, 1, function(v) all(diff(v) >= 0))  # resamples in which G* never falls as m grows
first_last <- bs[, length(m_levels)] > bs[, 1]                # resamples in which G* is larger at the largest m
gstar <- list(G_levels = glevels, G_max = gmax, n_seeds = length(seeds), table = gtab,
              boot_median_nondecreasing = all(diff(med) >= 0),
              boot_median_last_gt_first = tail(med, 1) > med[1],
              p_boot_nondecreasing_and_last_gt_first = mean(monotone_boot & first_last),
              rule = "smallest G whose paired 95% t CI of acc(G) - acc(Gmax) lies above -delta; Gmax if none")

# ---------------
# H2a - do finer gates help more when more bands are mixed?  (G by m interaction in a mixed model, LRT)
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))  # fitting settings for the logistic model
fw <- fit_warnings(glmer(success ~ log2G * log2m + (1 | seed), data = e2, family = binomial, control = ctrl))  # with the interaction
fw0 <- fit_warnings(glmer(success ~ log2G + log2m + (1 | seed), data = e2, family = binomial, control = ctrl))  # without it
pc <- profile_ci(fw$fit, "log2G:log2m")  # 95 % interval of the interaction coefficient
add_test("H2a", "H2a: G* increases with m (log2G x log2m interaction > 0)", "confirmatory",
         "glmer(success ~ log2G * log2m + (1|seed), binomial); LRT for the interaction",
         n = nrow(e2), estimate = fixef(fw$fit)[["log2G:log2m"]], ci = pc$ci,
         p = anova(fw0$fit, fw$fit)[["Pr(>Chisq)"]][2],  # likelihood-ratio test (LRT) of the interaction
         note = paste0("CI: ", pc$type, ". Success = macro acc >= 0.90 (bimodality switch). ", singular_note(fw)),
         extra = list(coefficients = as.list(fixef(fw$fit)), success_rate = mean(e2$success)))

# secondary, the originally planned linear model on logit accuracy
fl <- fit_warnings(lmer(logit_acc ~ log2G * log2m + (1 | seed), data = e2, REML = FALSE))
fl0 <- fit_warnings(lmer(logit_acc ~ log2G + log2m + (1 | seed), data = e2, REML = FALSE))
pc <- profile_ci(fl$fit, "log2G:log2m")
add_test("H2a_lmm_logit_acc", "H2a (spec's original model)", "secondary",
         "lmer(logit acc ~ log2G * log2m + (1|seed)), ML; LRT for the interaction",
         n = nrow(e2), estimate = fixef(fl$fit)[["log2G:log2m"]], ci = pc$ci,
         p = anova(fl0$fit, fl$fit)[["Pr(>Chisq)"]][2], note = paste0("CI: ", pc$type, ". ", singular_note(fl)))

# ---------------
# H2b - with one band per sequence, is G = 1 equivalent to G = 32?  (TOST, H100 primary and A100 replication)
h2b_test <- function(id, hypothesis, x, seeds, label, tier) {
  x <- x[x$G %in% c(1, 32) & x$seed %in% seeds, ]
  d <- paired(x[x$G == 1, ], x[x$G == 32, ])  # accuracy at G = 1 minus G = 32 for each seed
  tost_test(id, hypothesis, d, sprintf("E2-ctrl m=4: acc(G=1) - acc(G=32); seeds %s (%s)", paste(names(d), collapse = ","), label), tier)
  TESTS[[id]]$seeds <<- as.list(as.integer(names(d)))
}
h2b_test("H2b", "H2b: between-sequence mixture, G=1 within delta of Gmax", runs[runs$exp == "E2ctrl", ],
         h2b_seeds, "DEV-15: 0-7 H100", "confirmatory")
h2b_test("H2b_rep_a100", "H2b replication (DEV-15, A100 set): G=1 within delta of Gmax",
         rbind(runs[runs$exp == "E2ctrl" & runs$seed %in% 0:3, ],       # seeds 0 to 3 were only run on H100
               runs[runs$exp == "E2ctrla100" & runs$seed %in% 4:7, ]),  # seeds 4 to 7 come from the A100 runs
         cut$h2b$a100_complete_seeds, "DEV-14: 0-3 H100, 4-7 A100", "secondary")

# ---------------
# H3 - are four heads equivalent to one head with the same H*G?  (TOST at each H*G, plus an LRT for a head effect)
h3_test <- function(id, e3, h1, seeds, label, tier = "confirmatory", pre = "") {
  e3 <- e3[e3$seed %in% seeds, ]
  e3$HG <- e3$H * e3$G
  h1c <- h1[h1$seed %in% seeds & h1$m %in% unique(e3$m) & h1$G %in% unique(e3$HG), ]  # one-head cells with the same m and H*G
  h1c$HG <- h1c$H * h1c$G
  dat <- rbind(e3, h1c)
  dat[c("fHG", "fm", "fH")] <- lapply(dat[c("HG", "m", "H")], factor)  # as categories, one level per value
  hgs <- sort(intersect(unique(e3$HG), unique(h1c$HG)))
  ps <- c()
  for (hg in hgs) {
    d <- paired(e3[e3$HG == hg, ], h1c[h1c$HG == hg, ], by = c("seed", "m"))  # four heads minus one head for each seed
    r <- tost_test(sprintf("%s_TOST_HG%d", id, hg), paste0(pre, "H3a: H=4 equivalent to H=1 at matched H*G"), d,
                   sprintf("acc(H=4, G=%d) - acc(H=1, G=%d), paired by seed (mean over m)", hg / 4, hg), tier)
    ps <- c(ps, r$p)
  }
  fw1 <- fit_warnings(lmer(logit_acc ~ fHG * fm + (1 | seed), data = dat, REML = FALSE))       # model without a head effect
  fw2 <- fit_warnings(lmer(logit_acc ~ fHG * fm + fH + (1 | seed), data = dat, REML = FALSE))  # same model with a head effect
  a <- anova(fw1$fit, fw2$fit)  # likelihood-ratio test (LRT), does the head effect improve the fit
  lrt_p <- a[["Pr(>Chisq)"]][2]
  add_test(paste0(id, "_LRT"), paste0(pre, "H3: does H improve on f(log2(H*G))?"), tier,
           "lmer(logit acc ~ factor(HG) * factor(m) [+ factor(H)] + (1|seed)), ML; LRT, AIC",
           n = nrow(dat), estimate = fixef(fw2$fit)[["fH4"]], p = lrt_p,
           note = paste("part of the H3 decision (alpha unadjusted); estimate = H=4 effect on logit acc.", singular_note(fw2)),
           extra = list(aic_without_H = a$AIC[1], aic_with_H = a$AIC[2]))
  add_test(id, paste0(pre, "H3a: heads substitute for within-head granularity (intersection-union)"), tier,
           "IUT: max of the TOST p-values at every matched H*G", n = length(seeds),
           p = max(ps),  # every equivalence test must pass, so the claim takes their largest p-value
           note = sprintf("%s, %d seeds (%s); matched H*G: %s; LRT p = %s", label, length(seeds), paste(seeds, collapse = ","), paste(hgs, collapse = ", "), format(lrt_p, digits = 3)),
           extra = list(lrt_p = lrt_p, matched_HG = hgs, seeds = as.list(seeds)))
}
h3_test("H3", runs[runs$exp == "E3", ], e2, h3_seeds, "E3 vs E2 (H100, DEV-15)")
h3_test("H3_rep_a100", runs[runs$exp == "E3a100", ],  # the replication uses separate runs on A100 GPUs
        runs[runs$exp == "E2a100" & runs$H == 1 & runs$mixture == "within", ],
        as.integer(cut$h3$a100_complete_seeds), "E3a100 vs E2a100 (A100, DEV-14)",
        tier = "secondary", pre = "Replication (DEV-15, A100 set): ")

# ---------------
# H5  do the long-lived gate groups carry the long-lag memory  (ablation drops, bootstrap CI and Wilcoxon test)
ab <- read.csv(ARGS$ablation, stringsAsFactors = FALSE)
ab$drop <- ab$acc_baseline - ab$acc_ablated  # accuracy lost when a set of gate groups is switched off
h5_runs <- do.call(rbind, lapply(split(ab, ab$run_id), function(d) {
  lb <- max(d$band_id)  # the longest band of the run
  get <- function(cond) d$drop[d$condition == cond & d$band_id == lb]
  data.frame(run_id = d$run_id[1], long_band = lb, drop_long = get("long"), drop_random = get("random"),
             drop_short = get("short"))
}))
h5_runs <- merge(h5_runs, runs[c("run_id", "G", "m", "seed")], by = "run_id", all.x = TRUE)
h5_runs$diff_vs_random <- h5_runs$drop_long - h5_runs$drop_random
h5_runs$diff_vs_short <- h5_runs$drop_long - h5_runs$drop_short
write.csv(h5_runs, file.path(ARGS$out, "tables", "h5_drops.csv"), row.names = FALSE)
for (cmp in c("random", "short")) {
  d <- h5_runs[[paste0("diff_vs_", cmp)]]  # extra drop from removing the longest-lived groups, per run
  wt <- (wilcox.test(d, mu = 0, exact = FALSE))  # signed-rank test that the typical difference is zero
  add_test(paste0("H5_long_vs_", cmp),
           sprintf("H5: ablating the longest 20%% drops long-band acc more than the %s 20%%", cmp), "confirmatory", "paired drop difference; bootstrap 95% CI over runs + Wilcoxon signed-rank",
           n = length(d), estimate = mean(d), ci_boot = boot_mean_ci(d), p = wt$p.value, note = sprintf("long band per run (b%s); %d runs (spec: 32)", paste(unique(h5_runs$long_band), collapse = "/"), length(d)),
           extra = list(median = median(d)))
}

# ---------------
# Uncued keys - accuracy at G = 32 minus G = 1 for each seed, with its 95 % t interval  (exploratory)
un <- runs[runs$exp == "uncued", ]
d <- paired(un[un$G == 32, ], un[un$G == 1, ])
add_test("Uncued_G32_minus_G1", "Uncued keys: acc(G=32) - acc(G=1), descriptive", "exploratory", "paired difference with its 95% t interval; not a registered test", n = length(d),
         estimate = mean(d), ci = mean(d) + c(-1, 1) * qt(0.975, length(d) - 1) * sd(d) / sqrt(length(d)), note = "uncued m=4: acc(G=32) - acc(G=1), paired by seed")

# ---------------
# Holm correction over the 8 confirmatory tests
holm_p <- sapply(HOLM_FAMILY, function(id) TESTS[[id]]$p)
holm_adj <- p.adjust(holm_p, method = "holm")  # raises the 8 p-values so the chance of any false positive stays at alpha
for (id in HOLM_FAMILY) {
  t <- TESTS[[id]]
  t$p_holm <- holm_adj[[id]]
  ok <- t$p_holm < ALPHA
  t$pass <- switch(sub("_.*", "", id),  # the estimate or interval must also point the way the hypothesis says
    H1 = ok && t$ci_lo > -DELTA,
    H2a = ok && t$estimate > 0 && t$ci_lo > 0,
    H5 = ok && t$estimate > 0 && t$ci_boot_lo > 0,
    ok)
  TESTS[[id]] <- t
}

# ---------------
# Time to learn  does G change how soon a band leaves chance  (Cox models, exploratory)
e2_long <- merge(long[long$exp == "E2" & long$H == 1 & long$mixture == "within", c("run_id", "G", "m", "seed", "band_id", "steps", "steps_to_leave_chance_band")],runs[c("run_id")], by = "run_id")  # one row per E2 run and band
e2_long$learned <- as.integer(!is.na(e2_long$steps_to_leave_chance_band))  # 1 if the band left chance during training
# a band that never left chance is censored at the step budget
e2_long$time <- ifelse(e2_long$learned == 1, e2_long$steps_to_leave_chance_band, e2_long$steps)
e2_long$log2G <- log2(e2_long$G)
cox_fit <- function(id, d, label, robust) {  # Cox model of the time until a band leaves chance
  f <- if (robust) Surv(time, learned) ~ log2G + strata(seed) + cluster(run_id)  # cluster allows for several bands per run
       else Surv(time, learned) ~ log2G + strata(seed)                          # strata compares runs within the same seed
  fw <- fit_warnings(coxph(f, data = d))
  s <- summary(fw$fit)
  add_test(id, "time-to-learn vs G (hazard ratio per doubling of G)", "exploratory",
           paste0("coxph(Surv(time, learned) ~ log2G + strata(seed)", if (robust) " + cluster(run_id)" else "", ")"),
           n = nrow(d), estimate = s$conf.int[1, "exp(coef)"],  # hazard ratio, above 1 means larger G learns sooner
           ci = as.numeric(s$conf.int[1, c("lower .95", "upper .95")]), p = s$coefficients[1, ncol(s$coefficients)],
           note = paste0(label, "; events ", sum(d$learned), "; censored at the step budget. ", paste(fw$warnings, collapse = "; ")))
}
cox_fit("TTL_cox_all", e2_long, "E2, all run x band rows", TRUE)
for (m in sort(unique(e2_long$m))) cox_fit(sprintf("TTL_cox_m%d", m), e2_long[e2_long$m == m, ], sprintf("E2 m=%d, all bands", m), m > 1)

# ---------------
# Verdicts, one per hypothesis, from the pass flags of its tests (to verify the paper's claims)
pass_of <- function(id) TESTS[[id]]$pass
primary <- list(dev15_primary = "h100", dev15_branch = "all 52 H100 runs at the cutoff")
verdicts <- list()

h1p <- sapply(c("H1_b0", "H1_b7", "H1_b3"), pass_of)
verdicts$H1 <- list(verdict = c("rejected", "rejected", "partial", "confirmed")[sum(h1p) + 1], rule = "confirmed if in all three bands the 95% CI of acc(G=1) - acc(Gmax) lies above -delta (and Holm p < alpha); partial if 2 of 3", detail = as.list(h1p))

h2a_pass <- pass_of("H2a")
gs_ok <- gstar$boot_median_nondecreasing && gstar$boot_median_last_gt_first

verdicts$H2a <- list(verdict = if (h2a_pass && gs_ok) "confirmed" else "not confirmed", rule = "interaction > 0 with CI excluding 0 (Holm) and bootstrap G*(m) non-decreasing with G*(max m) > G*(min m)", interaction_pass = h2a_pass, gstar_pattern = gs_ok)

verdicts$H2b <- c(list(verdict = if (pass_of("H2b")) "confirmed" else "not confirmed", rule = "equivalence (TOST, Holm)", n_seeds = length(h2b_seeds), seeds = as.list(h2b_seeds)), primary)
lrt_p <- TESTS$H3$lrt_p

h3p <- pass_of("H3")

verdicts$H3 <- c(list(verdict = if (lrt_p < ALPHA) "H3b supported (H matters)" else if (h3p) "H3a supported (substitution)" else "inconclusive", rule = "H3a if the LRT finds no H effect and all TOSTs pass (IUT, Holm); H3b if the LRT finds an H effect; a non-significant LRT alone is inconclusive", lrt_p = lrt_p, iut_pass = h3p, n_seeds = length(h3_seeds), seeds = as.list(h3_seeds)), primary)

verdicts$H4 <- list(verdict = "exploratory (not tested here)", rule = "BIC-selected GMM k within +-1 of m in Gmax runs; computed by analysis/figures.py (h4_gmm.json)")

h5p <- sapply(c("H5_long_vs_random", "H5_long_vs_short"), pass_of)
verdicts$H5 <- list(verdict = if (all(h5p)) "confirmed" else "not confirmed", rule = "paired drop difference > 0 with CI excluding 0 for both comparisons (Holm)", detail = as.list(h5p))

vt <- do.call(rbind, lapply(names(verdicts), function(h) data.frame(hypothesis = h, verdict = verdicts[[h]]$verdict, rule = verdicts[[h]]$rule)))
write.csv(vt, file.path(ARGS$out, "tables", "verdicts.csv"), row.names = FALSE)

# ---------------
# Outputs, tests.csv with one row per test and results.json with everything
flat_cols <- c("id", "hypothesis", "tier", "holm", "method", "n", "estimate", "ci_lo", "ci_hi", "ci_boot_lo", "ci_boot_hi", "p", "p_holm", "pass", "note")
tt <- do.call(rbind, lapply(TESTS, function(t) as.data.frame(t[flat_cols], stringsAsFactors = FALSE)))
tt <- tt[order(match(tt$tier, c("confirmatory", "secondary", "exploratory")), !tt$holm), ]  # Holm tests first
write.csv(tt, file.path(ARGS$out, "tables", "tests.csv"), row.names = FALSE)

result <- list(
  meta = list(runs_csv = normalizePath(ARGS$runs), ablation_csv = ARGS$ablation,
              n_runs = nrow(runs), n_failed = sum(runs$failed), n_acc_imputed = sum(runs$acc_imputed),
              delta = DELTA, alpha = ALPHA, bootstrap_reps = B, bootstrap_seed = BOOT_SEED,
              success_acc = SUCCESS_ACC, learned_acc = LEARNED_ACC, holm_family = HOLM_FAMILY,
              R = R.version.string,
              packages = lapply(c(lme4 = "lme4", survival = "survival", boot = "boot", jsonlite = "jsonlite"), function(p) as.character(packageVersion(p)))),
  verdicts = verdicts,
  tests = unname(TESTS),
  G_star = gstar,
  dev15 = list(cutoff = cut$cutoff, h100_tail_present = cut$h100_tail_present,  # figures.py reads the seeds below
               h3 = list(primary = "h100", branch = primary$dev15_branch, seeds = as.list(h3_seeds)),
               h2b = list(primary = "h100", branch = primary$dev15_branch, seeds = as.list(h2b_seeds))),
  descriptives = list(cells = desc)
)

write_json(result, file.path(ARGS$out, "results.json"), auto_unbox = TRUE, pretty = TRUE, na = "null", digits = NA, null = "null")
cat(sprintf("%d runs (%d failed); %d tests -> %s\n", nrow(runs), sum(runs$failed), length(TESTS), file.path(ARGS$out, "results.json")))
for (h in names(verdicts)) cat(sprintf("  %-4s %s\n", h, verdicts[[h]]$verdict))
