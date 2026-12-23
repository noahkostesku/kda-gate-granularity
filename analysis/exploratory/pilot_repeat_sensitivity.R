# Post hoc sensitivity check, not pre-registered: H2a, G*(4), H3 and H5 without the registered runs that repeat a pilot run
# 10 of the 336 registered runs have the configuration, seed and exact result of a pilot run (DEVIATIONS.md, item i), so
# their results were known before registration. Here those runs are left out and everything else stays as registered
# This file was committed before it was first run, with the method and the reading rules below fixed. It is not blind:
# every result on the full data, including the seed means of the H3 and H5 checks, had already been seen
#
# Method: runs are left out, not whole seeds
#   repeats   non-pilot runs with the configuration, seed and per-band test accuracy of a pilot run (must be 10:
#             E2 at m = 4, G = 1 and 32, seeds 0-3, and E3 at m = 4, G = 1, seeds 0 and 1)
#   H2a       the registered mixed model and likelihood-ratio test on the 184 remaining E2 runs, and the secondary model
#   G*(4)     the registered rule on the 4 seeds that keep both cells of a pair (4-7). Descriptive only: no bootstrap,
#             no part in any verdict
#   H3        for seeds 0 and 1 the matched cell m = 4, H*G = 4 is dropped on both sides, four heads and one head
#             registered equivalence tests: 8 seeds, each averaged over the m it has left
#             registered likelihood-ratio test: 92 runs
#             seed-level check as in h3_seed_clustered.R: each seed averaged over its remaining matched cells (5 or 6)
#   H5        registered test on the 28 remaining ablated runs
#             seed-level check as in h5_seed_clustered.R: each seed averaged over its remaining runs (3 or 4)
#   Holm      recomputed over the 8 registered tests with the new p-values of H2a, H3 and H5, for information only
#   H1, H2b   not rerun. The script checks that they use none of the repeats
# Every number is also computed on the full data with the same code and must equal the registered output
#
# Reading rules, fixed in advance
#   seed level   as in the two earlier checks: exact p below 0.05 and bootstrap interval above 0 (for H5 in both
#                comparisons). Otherwise the result is "not established at the seed level" once the repeats are left out,
#                and the paper says so wherever it claims that result
#   registered   a result is called unchanged if it falls on the same side of its registered rule as on the full data
#   The registered verdicts in stats.R do not change either way
#
#   Rscript analysis/exploratory/pilot_repeat_sensitivity.R

for (p in c("lme4", "boot")) suppressPackageStartupMessages(library(p, character.only = TRUE))

RUNS <- "results/final/runs.csv"
ABLATION <- "results/final/ablation.csv"
TABLES <- "results/final/analysis/tables"
OUT <- "results/final/exploratory/pilot_repeat_sensitivity.csv"
TEX <- "paper/numbers_sensitivity.tex"
B <- 10000L  # bootstrap resamples, as in stats.R

load_from <- function(file, names) {  # take the named definitions from a script without running the rest of it
  for (e in parse(file)) if (is.call(e) && identical(e[[1]], as.name("<-")) && as.character(e[[2]])[1] %in% names) eval(e, globalenv())
  stopifnot(all(sapply(names, exists)))
}
load_from("analysis/stats.R", c("SUCCESS_ACC", "DELTA", "ALPHA", "BOOT_SEED", "HOLM_FAMILY", "tost", "noninf", "boot_mean_ci",
                                "paired", "gstar_of", "profile_ci", "fit_warnings", "singular_note", "ctrl"))
load_from("analysis/exploratory/h5_seed_clustered.R", c("exact_signed_rank", "seed_boot_ci"))

# ---------------
# data, one row per run, as in stats.R
long <- read.csv(RUNS, stringsAsFactors = FALSE)
stopifnot(!anyNA(long$test_acc))
long <- long[order(long$run_id, long$band_id), ]
runs <- do.call(rbind, lapply(split(long, long$run_id), function(d) data.frame(
  run_id = d$run_id[1], exp = d$exp[1], H = d$H[1], G = d$G[1], m = d$m[1], mixture = d$mixture[1], seed = d$seed[1],
  bands = paste(d$band_id, collapse = "-"), acc = mean(d$test_acc), n_queries = sum(d$n_queries),
  config = paste(d$H[1], d$d_k[1], d$G[1], d$mixture[1], d$key_cue[1], d$load_N[1], d$lr[1], d$steps[1], d$seed[1], paste(d$band_id, collapse = "-")),
  result = paste(sprintf("%.17g", d$test_acc), collapse = " "), stringsAsFactors = FALSE)))
runs$success <- as.integer(runs$acc >= SUCCESS_ACC)
eps <- 0.5 / runs$n_queries
runs$logit_acc <- qlogis(pmin(pmax(runs$acc, eps), 1 - eps))
runs$log2G <- log2(runs$G)
runs$log2m <- log2(runs$m)
runs$HG <- runs$H * runs$G

# ---------------
# the repeats, found from the data
pilot <- grepl("^pilot", runs$run_id)
key <- paste(runs$config, runs$result)
repeats <- runs[!pilot & key %in% key[pilot], ]
expected <- c(sprintf("E2 4 %d %d", rep(c(1, 32), each = 4), 0:3), "E3 4 1 0", "E3 4 1 1")
stopifnot(nrow(repeats) == 10, setequal(with(repeats, paste(exp, m, G, seed)), expected))

is_e2 <- runs$exp == "E2" & runs$H == 1 & runs$mixture == "within"
h1_h2b <- runs$exp %in% c("E1", "E2ctrl", "E2ctrla100") | (is_e2 & runs$m == 1)  # every run that H1 and H2b read
stopifnot(!any(runs$run_id[h1_h2b] %in% repeats$run_id))
cat("H1 and H2b use none of the", nrow(repeats), "repeats\n")

# ---------------
# ablation drops on b7, one row per ablated run, as in stats.R
ab <- read.csv(ABLATION, stringsAsFactors = FALSE)
ab <- ab[ab$band_id == 7, ]
ab$drop <- ab$acc_baseline - ab$acc_ablated
h5 <- reshape(ab[c("run_id", "condition", "drop")], idvar = "run_id", timevar = "condition", direction = "wide")
h5 <- merge(h5, runs[c("run_id", "G", "m", "seed")], by = "run_id")
h5$diff_vs_random <- h5$drop.long - h5$drop.random
h5$diff_vs_short <- h5$drop.long - h5$drop.short
stopifnot(nrow(h5) == 32)

# ---------------
# every reported result for one choice of runs, as one row per quantity
row <- function(id, n, estimate = NA, lo = NA, hi = NA, p = NA, positive = NA, note = "") data.frame(id, n, estimate, lo, hi, p, positive, note)
seed_row <- function(id, d) {  # the seed-level check of h3_seed_clustered.R and h5_seed_clustered.R
  ci <- seed_boot_ci(d)
  row(id, length(d), mean(d), ci[1], ci[2], exact_signed_rank(d), sum(d > 0))
}

analyse <- function(drop) {
  e2 <- runs[is_e2 & !runs$run_id %in% drop, ]
  e2_all <- runs[is_e2, ]
  e3 <- runs[runs$exp == "E3" & !runs$run_id %in% drop, ]
  out <- list()

  # H2a, the registered model and the secondary one
  fw <- fit_warnings(glmer(success ~ log2G * log2m + (1 | seed), data = e2, family = binomial, control = ctrl))
  fw0 <- fit_warnings(glmer(success ~ log2G + log2m + (1 | seed), data = e2, family = binomial, control = ctrl))
  pc <- profile_ci(fw$fit, "log2G:log2m")
  out$h2a <- row("H2a", nrow(e2), fixef(fw$fit)[["log2G:log2m"]], pc$ci[1], pc$ci[2], anova(fw0$fit, fw$fit)[["Pr(>Chisq)"]][2],
                 note = paste(pc$type, singular_note(fw)))
  fl <- fit_warnings(lmer(logit_acc ~ log2G * log2m + (1 | seed), data = e2, REML = FALSE))
  fl0 <- fit_warnings(lmer(logit_acc ~ log2G + log2m + (1 | seed), data = e2, REML = FALSE))
  pc <- profile_ci(fl$fit, "log2G:log2m")
  out$h2a2 <- row("H2a_lmm_logit_acc", nrow(e2), fixef(fl$fit)[["log2G:log2m"]], pc$ci[1], pc$ci[2],
                  anova(fl0$fit, fl$fit)[["Pr(>Chisq)"]][2], note = paste(pc$type, singular_note(fl)))

  # G*(4), on the seeds that keep every pair
  d4 <- e2[e2$m == 4, ]
  W <- with(d4, tapply(acc, list(seed, G), mean))
  W <- W[complete.cases(W), , drop = FALSE]
  gl <- as.numeric(colnames(W))
  out$gstar <- row("Gstar4", nrow(W), gstar_of(W, gl), note = paste("seeds", paste(rownames(W), collapse = ",")))
  for (g in gl[gl < 32]) {
    r <- noninf(W[, as.character(g)] - W[, "32"])
    out[[paste0("g", g)]] <- row(sprintf("Gstar_m4_G%d", g), r$n, r$estimate, r$ci95[1], r$ci95[2], r$p)
  }

  # H3, with the matched one-head run of a dropped four-head run dropped too
  one <- e2_all[e2_all$m %in% c(4, 8) & e2_all$HG %in% c(4, 8, 16), ]
  one <- one[paste(one$seed, one$m, one$HG) %in% paste(e3$seed, e3$m, e3$HG), ]
  stopifnot(nrow(one) == nrow(e3))
  ps <- c()
  for (hg in c(4, 8, 16)) {
    r <- tost(paired(e3[e3$HG == hg, ], one[one$HG == hg, ], by = c("seed", "m")))
    out[[paste0("t", hg)]] <- row(sprintf("H3_TOST_HG%d", hg), r$n, r$estimate, r$ci95[1], r$ci95[2], r$p)
    ps <- c(ps, r$p)
  }
  out$h3 <- row("H3", 8, p = max(ps))
  dat <- rbind(e3, one)
  dat[c("fHG", "fm", "fH")] <- lapply(dat[c("HG", "m", "H")], factor)
  f1 <- fit_warnings(lmer(logit_acc ~ fHG * fm + (1 | seed), data = dat, REML = FALSE))
  f2 <- fit_warnings(lmer(logit_acc ~ fHG * fm + fH + (1 | seed), data = dat, REML = FALSE))
  out$lrt <- row("H3_LRT", nrow(dat), fixef(f2$fit)[["fH4"]], p = anova(f1$fit, f2$fit)[["Pr(>Chisq)"]][2], note = singular_note(f2))
  mm <- merge(e3, one, by = c("seed", "m", "HG"), suffixes = c("_four", "_one"))
  mm$d <- mm$logit_acc_four - mm$logit_acc_one
  mm$da <- mm$acc_four - mm$acc_one
  out$h3s <- seed_row("H3_seed", as.numeric(tapply(mm$d, mm$seed, mean)))
  out$h3a <- row("H3_seed_acc", 8, mean(tapply(mm$da, mm$seed, mean)), note = "accuracy, description only")

  # H5, the registered test and the seed-level check
  h <- h5[!h5$run_id %in% drop, ]
  for (cmp in c("random", "short")) {
    d <- h[[paste0("diff_vs_", cmp)]]
    ci <- boot_mean_ci(d)
    out[[paste0("h5", cmp)]] <- row(paste0("H5_long_vs_", cmp), length(d), mean(d), ci[1], ci[2], wilcox.test(d, mu = 0, exact = FALSE)$p.value, sum(d > 0))
    out[[paste0("h5s", cmp)]] <- seed_row(paste0("H5_seed_vs_", cmp), as.numeric(tapply(d, h$seed, mean)))
  }
  do.call(rbind, out)
}

full <- analyse(character())
less <- analyse(repeats$run_id)

# ---------------
# the full-data numbers must equal the registered output and the two earlier seed-level checks
tests <- read.csv(file.path(TABLES, "tests.csv"), stringsAsFactors = FALSE)
same <- function(a, b, tol = 1e-6) all(is.na(a) == is.na(b)) && all(abs(a - b) <= tol * pmax(1, abs(b)), na.rm = TRUE)
for (id in intersect(full$id, tests$id)) {
  f <- full[full$id == id, ]
  t <- tests[tests$id == id, ]
  boot_ci <- grepl("^H5", id)
  stopifnot(same(f$n, t$n), same(f$estimate, t$estimate), same(f$p, t$p),
            same(c(f$lo, f$hi), if (boot_ci) c(t$ci_boot_lo, t$ci_boot_hi) else c(t$ci_lo, t$ci_hi)))
}
s3 <- subset(read.csv("results/final/exploratory/h3_seed_clustered.csv"), set == "h100")
s5 <- read.csv("results/final/exploratory/h5_seed_clustered.csv")
for (k in list(list("H3_seed", s3$estimate_logit, s3), list("H5_seed_vs_random", s5$estimate[1], s5[1, ]), list("H5_seed_vs_short", s5$estimate[2], s5[2, ]))) {
  f <- full[full$id == k[[1]], ]
  stopifnot(same(c(f$estimate, f$lo, f$hi, f$p, f$positive), c(k[[2]], k[[3]]$ci_boot_lo, k[[3]]$ci_boot_hi, k[[3]]$p_exact_wilcoxon, k[[3]]$n_seeds_positive)))
}
cat("full data: every number equals the registered output (", length(intersect(full$id, tests$id)), "tests ) and the seed-level checks\n")

# ---------------
# Holm over the 8 registered tests, and whether each rule is met
holm <- function(x) {
  p <- setNames(tests$p, tests$id)[HOLM_FAMILY]
  new <- intersect(HOLM_FAMILY, x$id)
  p[new] <- x$p[match(new, x$id)]
  p.adjust(p, method = "holm")
}
judge <- function(x) {
  h <- holm(x)
  x$p_holm <- unname(h[x$id])
  x$meets_rule <- NA
  g <- function(id) x$id == id
  x$meets_rule[g("H2a")] <- with(x[g("H2a"), ], p_holm < ALPHA && lo > 0)
  x$meets_rule[g("H3")] <- x$p_holm[g("H3")] < ALPHA
  x$meets_rule[g("H3_LRT")] <- x$p[g("H3_LRT")] < ALPHA
  for (id in c("H5_long_vs_random", "H5_long_vs_short")) x$meets_rule[g(id)] <- with(x[g(id), ], p_holm < ALPHA && lo > 0)
  for (id in c("H3_seed", "H5_seed_vs_random", "H5_seed_vs_short")) x$meets_rule[g(id)] <- with(x[g(id), ], p < ALPHA && lo > 0)
  x
}
full <- judge(full)
less <- judge(less)
res <- merge(full, less, by = "id", suffixes = c("_all", "_without"), sort = FALSE)
write.csv(res, OUT, row.names = FALSE)

# ---------------
# LaTeX macros, for the results without the repeats
signed <- function(x, digits) sprintf("\\ensuremath{%s}%.*f", ifelse(round(x, digits) < 0, "-", "+"), digits, abs(x))
pval <- function(p) if (p < 0.001) sub("e([-+])0*([0-9]+)", "\\\\times10^{\\1\\2}", sprintf("\\ensuremath{%.1e}", p)) else sprintf("%.3f", p)
macro <- function(name, value) sprintf("\\newcommand{\\%s}{%s}", name, value)
NAMES <- c(H2a = "SensHTwoa", Gstar4 = "SensGstar", Gstar_m4_G1 = "SensGstarGone", H3_TOST_HG4 = "SensHThreeHGFour", H3 = "SensHThree", H3_LRT = "SensHThreeLRT", H3_seed = "SensHThreeSeed",
           H5_long_vs_random = "SensHFiveRandom", H5_long_vs_short = "SensHFiveShort", H5_seed_vs_random = "SensHFiveSeedRandom", H5_seed_vs_short = "SensHFiveSeedShort")
tex <- c("% written by analysis/exploratory/pilot_repeat_sensitivity.R, do not edit by hand", "% post hoc, results without the registered runs that repeat a pilot run")
for (id in names(NAMES)) {
  x <- less[less$id == id, ]
  points <- grepl("^H5|^Gstar_m4|^H3_TOST", id)  # accuracy differences are printed in points
  k <- if (points) 100 else 1
  dg <- if (points) 1 else if (id == "H2a") 3 else 2
  tex <- c(tex, macro(paste0(NAMES[[id]], "N"), x$n))
  if (id == "Gstar4") tex <- c(tex, macro("SensGstarPoint", x$estimate))
  else if (!is.na(x$estimate)) tex <- c(tex, macro(paste0(NAMES[[id]], "Est"), signed(k * x$estimate, dg)))
  if (!is.na(x$lo)) tex <- c(tex, macro(paste0(NAMES[[id]], "Lo"), signed(k * x$lo, dg)), macro(paste0(NAMES[[id]], "Hi"), signed(k * x$hi, dg)))
  if (!is.na(x$p)) tex <- c(tex, macro(paste0(NAMES[[id]], "P"), pval(x$p)))
  if (!is.na(x$p_holm)) tex <- c(tex, macro(paste0(NAMES[[id]], "PHolm"), pval(x$p_holm)))
  if (!is.na(x$positive)) tex <- c(tex, macro(paste0(NAMES[[id]], "NPos"), x$positive))
}
writeLines(tex, TEX)

options(width = 200)
show <- c("id", "n", "estimate", "lo", "hi", "p", "p_holm", "positive", "meets_rule")
cat("\nALL RUNS\n"); print(full[show], digits = 3, row.names = FALSE)
cat("\nWITHOUT THE REPEATS\n"); print(less[show], digits = 3, row.names = FALSE)
cat("\nnotes:", paste(less$id, less$note, sep = ": ")[less$note != ""], sep = "\n  ")
