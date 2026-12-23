# Post hoc H5 check at the seed level, not pre-registered, unadjusted and outside the Holm family
# The registered H5 test treats the 32 ablated runs as independent, but they come from 8 seeds with 4 runs each
# (G 16 and 32, m 4 and 8), so here each seed counts once
# This file was committed before it was first run, with the method and the reading rule below fixed
#
# Method, for longest minus random and longest minus shortest
#   unit      the mean over a seed's 4 runs of the b7 accuracy-drop difference, so n = 8
#   test      exact two-sided Wilcoxon signed-rank test of the 8 seed means against 0, from all 2^8 sign patterns
#   interval  95 % percentile bootstrap of the mean, resampling whole seeds, 10,000 resamples, seed 4451
#   check     95 % paired t interval and p-value on the same 8 means
# Reading rule: H5 holds at the seed level if, for both comparisons, the exact p is below 0.05 and the bootstrap
#   interval is above 0. Otherwise it is "not established at the seed level", which is not evidence of no effect,
#   since 8 seeds give low power (the smallest possible exact p is 2/256)
# The registered verdict in stats.R does not change either way
#
#   Rscript analysis/exploratory/h5_seed_clustered.R

suppressPackageStartupMessages(library(boot))

ALPHA <- 0.05
B <- 10000L          # bootstrap resamples, as in stats.R
BOOT_SEED <- 4451L   # bootstrap seed, as in stats.R
IN <- "results/final/analysis/tables/h5_drops.csv"  # one row per ablated run, written by stats.R
OUT <- "results/final/exploratory"
TEX <- "paper/numbers_posthoc.tex"                  # the same numbers as LaTeX macros for the paper

runs <- read.csv(IN, stringsAsFactors = FALSE)
stopifnot(nrow(runs) == 32, all(runs$long_band == 7),  # 8 seeds, each with the same 4 cells
          all(table(runs$seed) == 4), all(table(runs$seed, paste(runs$G, runs$m)) == 1))

seeds <- aggregate(cbind(diff_vs_random, diff_vs_short) ~ seed, runs, mean)  # one value per seed
stopifnot(nrow(seeds) == 8)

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

res <- do.call(rbind, lapply(c("random", "short"), function(cmp) {
  d <- seeds[[paste0("diff_vs_", cmp)]]
  ci <- seed_boot_ci(d)
  tt <- t.test(d)
  p <- exact_signed_rank(d)
  data.frame(comparison = paste0("long_vs_", cmp), n_seeds = length(d), n_seeds_positive = sum(d > 0),
             estimate = mean(d), sd = sd(d), p_exact_wilcoxon = p, ci_boot_lo = ci[1], ci_boot_hi = ci[2],
             ci_t_lo = tt$conf.int[1], ci_t_hi = tt$conf.int[2], p_t = tt$p.value,
             meets_rule = p < ALPHA && ci[1] > 0)
}))
holds <- all(res$meets_rule)

write.csv(seeds, file.path(OUT, "h5_seed_means.csv"), row.names = FALSE)
write.csv(res, file.path(OUT, "h5_seed_clustered.csv"), row.names = FALSE)

signed <- function(x) sprintf("\\ensuremath{%s}%.1f", ifelse(round(100 * x, 1) < 0, "-", "+"), abs(100 * x))  # points, one decimal
macro <- function(name, value) sprintf("\\newcommand{\\%s}{%s}", name, value)
tex <- c("% written by analysis/exploratory/h5_seed_clustered.R, do not edit by hand",
         "% post hoc H5 check with each seed counted once, unadjusted and outside the Holm family",
         macro("HFiveSeedN", res$n_seeds[1]))
for (i in 1:2) {
  id <- paste0("HFiveSeedVs", c("Random", "Short")[i])
  tex <- c(tex, macro(paste0(id, "Est"), signed(res$estimate[i])), macro(paste0(id, "NPos"), res$n_seeds_positive[i]),
           macro(paste0(id, "P"), sprintf("%.3f", res$p_exact_wilcoxon[i])),
           macro(paste0(id, "BootLo"), signed(res$ci_boot_lo[i])), macro(paste0(id, "BootHi"), signed(res$ci_boot_hi[i])),
           macro(paste0(id, "TLo"), signed(res$ci_t_lo[i])), macro(paste0(id, "THi"), signed(res$ci_t_hi[i])))
}
writeLines(tex, TEX)

print(seeds, digits = 3)
print(res, digits = 3)
cat(if (holds) "H5 holds at the seed level\n" else "H5 is not established at the seed level\n")
