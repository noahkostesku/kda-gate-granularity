# Post hoc H3 check at the seed level, not pre-registered, unadjusted and outside the Holm family
# The registered H3b test is a likelihood-ratio test on 96 runs from 8 seeds. Its mixed model gives each seed its own
# baseline but one common four-head effect, so it does not allow the effect to differ between seeds. Here each seed
# counts once
# This file was committed before it was first run, with the method and the reading rule below fixed. It is not blind:
# the registered result and the estimates per matched H*G (Table VII of the paper) had already been seen
#
# Method
#   unit      per seed, the mean over the 6 matched cells (H*G of 4, 8 and 16 by m of 4 and 8) of
#             logit accuracy with four heads minus logit accuracy with one head, so n = 8
#   outcome   macro accuracy on the logit scale, clamped as in stats.R
#   test      exact two-sided Wilcoxon signed-rank test of the 8 seed means against 0, from all 2^8 sign patterns
#   interval  95 % percentile bootstrap of the mean, resampling whole seeds, 10,000 resamples, seed 4451
#   check     95 % paired t interval and p-value on the same 8 means
#   the same difference in accuracy points is written out as a description only and plays no part in the rule
# Data sets, each analysed on its own
#   h100      E3 against E2, the main result
#   a100      E3a100 against E2a100, a rerun of the same seeds on other hardware, so not independent evidence
# Reading rule, applied to h100: H3b holds at the seed level if the exact p is below 0.05 and the bootstrap interval is
#   above 0. Otherwise it is "not established at the seed level", which is not evidence of no effect, since 8 seeds
#   give low power (the smallest possible exact p is 2/256)
# The registered verdict in stats.R does not change either way
#
#   Rscript analysis/exploratory/h3_seed_clustered.R

suppressPackageStartupMessages(library(boot))

ALPHA <- 0.05
B <- 10000L          # bootstrap resamples, as in stats.R
BOOT_SEED <- 4451L   # bootstrap seed, as in stats.R
IN <- "results/final/runs.csv"      # one row per run and band
OUT <- "results/final/exploratory"
TEX <- "paper/numbers_posthoc_h3.tex"  # the same numbers as LaTeX macros for the paper
SETS <- list(h100 = c(four = "E3", one = "E2"), a100 = c(four = "E3a100", one = "E2a100"))

long <- read.csv(IN, stringsAsFactors = FALSE)
stopifnot(!anyNA(long$test_acc))
runs <- merge(aggregate(cbind(acc = test_acc) ~ run_id + exp + H + G + m + seed, long, mean),  # macro accuracy per run
              aggregate(n_queries ~ run_id, long, sum), by = "run_id")
eps <- 0.5 / runs$n_queries  # half a query, as in stats.R
runs$logit_acc <- qlogis(pmin(pmax(runs$acc, eps), 1 - eps))
runs$HG <- runs$H * runs$G

exact_signed_rank <- function(d) {  # exact two-sided signed-rank p-value, ties get mid-ranks and zeros are dropped
  d <- d[d != 0]
  r <- rank(abs(d))
  signs <- as.matrix(expand.grid(rep(list(0:1), length(d))))  # every way to give the ranks a sign
  null <- as.vector(signs %*% r)
  mid <- sum(r) / 2
  mean(abs(null - mid) >= abs(sum(r[d > 0]) - mid) - 1e-9)
}

seed_boot_ci <- function(d) {  # as boot_mean_ci in stats.R, but each resampled unit is a seed
  set.seed(BOOT_SEED)
  bt <- boot(d, function(x, i) mean(x[i]), R = B)
  as.numeric(boot.ci(bt, conf = 0.95, type = "perc")$percent[4:5])
}

seed_means <- function(set) {  # one row per seed, the mean four-head minus one-head difference over the 6 matched cells
  cols <- c("seed", "m", "HG", "logit_acc", "acc")
  four <- runs[runs$exp == set[["four"]] & runs$H == 4, cols]
  one <- runs[runs$exp == set[["one"]] & runs$H == 1 & runs$HG %in% c(4, 8, 16) & runs$m %in% c(4, 8), cols]
  mm <- merge(four, one, by = c("seed", "m", "HG"), suffixes = c("_four", "_one"))
  stopifnot(nrow(four) == 48, nrow(one) == 48, nrow(mm) == 48, all(table(mm$seed) == 6))
  mm$diff_logit <- mm$logit_acc_four - mm$logit_acc_one
  mm$diff_acc <- mm$acc_four - mm$acc_one
  aggregate(cbind(diff_logit, diff_acc) ~ seed, mm, mean)
}

seeds <- do.call(rbind, lapply(names(SETS), function(s) cbind(set = s, seed_means(SETS[[s]]))))
res <- do.call(rbind, lapply(names(SETS), function(s) {
  d <- seeds$diff_logit[seeds$set == s]
  stopifnot(length(d) == 8)
  ci <- seed_boot_ci(d)
  tt <- t.test(d)
  p <- exact_signed_rank(d)
  data.frame(set = s, n_seeds = length(d), n_seeds_positive = sum(d > 0), estimate_logit = mean(d), sd_logit = sd(d),
             p_exact_wilcoxon = p, ci_boot_lo = ci[1], ci_boot_hi = ci[2], ci_t_lo = tt$conf.int[1],
             ci_t_hi = tt$conf.int[2], p_t = tt$p.value, estimate_acc = mean(seeds$diff_acc[seeds$set == s]),
             meets_rule = p < ALPHA && ci[1] > 0)
}))

write.csv(seeds, file.path(OUT, "h3_seed_means.csv"), row.names = FALSE)
write.csv(res, file.path(OUT, "h3_seed_clustered.csv"), row.names = FALSE)

signed <- function(x, digits) sprintf("\\ensuremath{%s}%.*f", ifelse(round(x, digits) < 0, "-", "+"), digits, abs(x))
macro <- function(name, value) sprintf("\\newcommand{\\%s}{%s}", name, value)
tex <- c("% written by analysis/exploratory/h3_seed_clustered.R, do not edit by hand",
         "% post hoc H3 check with each seed counted once, unadjusted and outside the Holm family",
         macro("HThreeSeedN", res$n_seeds[1]))
for (i in 1:2) {
  id <- c("HThreeSeed", "HThreeRepSeed")[i]
  tex <- c(tex, macro(paste0(id, "Est"), signed(res$estimate_logit[i], 2)), macro(paste0(id, "NPos"), res$n_seeds_positive[i]),
           macro(paste0(id, "P"), sprintf("%.3f", res$p_exact_wilcoxon[i])),
           macro(paste0(id, "BootLo"), signed(res$ci_boot_lo[i], 2)), macro(paste0(id, "BootHi"), signed(res$ci_boot_hi[i], 2)),
           macro(paste0(id, "TLo"), signed(res$ci_t_lo[i], 2)), macro(paste0(id, "THi"), signed(res$ci_t_hi[i], 2)),
           macro(paste0(id, "AccEst"), signed(100 * res$estimate_acc[i], 1)))
}
writeLines(tex, TEX)

print(seeds, digits = 3)
print(res, digits = 3)
cat(if (res$meets_rule[res$set == "h100"]) "H3b holds at the seed level\n" else "H3b is not established at the seed level\n")
