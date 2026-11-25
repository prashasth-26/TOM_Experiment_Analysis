# ============================================================================
# ToM_bayes_main.R — Bayes factors for the attentiveness effect (Claude, Nov 24 2026)
# ============================================================================
# Input : data/trial_summary/df_analysis_set_D.csv, written by Section 0.7 of
#         TOM_data_analysis_modeling.ipynb (the analysis set D: failed and empty trials
#         dropped, extra inattentive OOOO dropped, wrong-speed trials per DROP_SPEED_ANOMALY,
#         plus the frame metrics from code/frame_metrics.py).
# Output: results/bf_attentiveness.csv and results/bf_interaction.csv, and printed tables.
# Run   : Rscript code/ToM_bayes_main.R      (from anywhere inside the project)
#
# BF10 > 1 favours an attentiveness effect, < 1 favours none.
# Labels: 1-3 anecdotal, 3-10 moderate, 10-30 strong, > 30 very strong (and the reciprocals
# for evidence of no effect).
#
# Four versions per metric (Inattentive vs Attentive):
#   V1  the lab model, as in ToM_Analysis.R:  y ~ Attentive + Participant (random)
#       Ignores gate configuration. Inflated whenever the two conditions contain different
#       mixes of configurations (in the clean subset OOOO and XOXX-AS are attentive-only).
#   V2  + gate configuration (T_Config x side) in both models, cells with both conditions only.
#   V3  V2 + a separate attentiveness effect per participant (Attentive:Participant random),
#       the standard repeated-measures form.
#   V4  participant level: each participant's cell-matched Inattentive minus Attentive mean,
#       Bayesian paired t-test (ttestBF, r = 0.707). delta = its posterior standardized effect
#       (the Bayesian counterpart of d_z), median and 95% credible interval.
# Defaults otherwise as in BayesFactor (fixed-effect prior "medium", random "nuisance").
# ============================================================================
suppressMessages(library(BayesFactor))
set.seed(2026)

find_root <- function() {
  d <- normalizePath(getwd())
  repeat {
    if (dir.exists(file.path(d, "code")) && dir.exists(file.path(d, "data"))) return(d)
    up <- dirname(d); if (up == d) stop("run this from inside the project folder"); d <- up
  }
}
ROOT <- find_root()
dat <- read.csv(file.path(ROOT, "data", "trial_summary", "df_analysis_set_D.csv"))
dir.create(file.path(ROOT, "results"), showWarnings = FALSE)

# --- PARAMETERS -------------------------------------------------------------
METRICS <- c("avg_speed_A", "percent_looks_to_agent_A", "signed_shift",   # the three main metrics
             "avg_speed_whole", "geo35_A")                                 # secondary
SUBSETS <- c("clean", "differs")      # clean = agent's own gate open (identical agent path)
DROP_PARTICIPANTS <- c()              # e.g. c(12, 13) to see the 9-participant result
# ----------------------------------------------------------------------------

as_true <- function(x) as.character(x) %in% c("True", "TRUE", "true")
dat <- dat[!(dat$Participant %in% DROP_PARTICIPANTS), ]
dat$Attentive <- factor(as_true(dat$Attentive))
dat$Subset <- factor(ifelse(as_true(dat$agent_path_matched), "clean", "differs"))
dat$Participant <- factor(dat$Participant)
dat$Cell <- factor(paste(dat$T_Config, dat$SubjectLeft))

matched_cells <- function(x) {
  both <- names(which(tapply(x$Attentive, x$Cell, function(a) length(unique(a))) == 2))
  droplevels(x[x$Cell %in% both, ])
}
bf <- function(b) extractBF(b)$bf[1]

run_metric <- function(x, m, label) {
  x <- x[is.finite(x[[m]]), ]; x$y <- x[[m]]
  xm <- matched_cells(x)
  v1 <- anovaBF(y ~ Attentive + Participant, data = x, whichRandom = "Participant", progress = FALSE)
  v2 <- lmBF(y ~ Attentive + Cell + Participant, data = xm, whichRandom = "Participant", progress = FALSE) /
        lmBF(y ~ Cell + Participant, data = xm, whichRandom = "Participant", progress = FALSE)
  v3 <- lmBF(y ~ Attentive + Cell + Participant + Attentive:Participant, data = xm,
             whichRandom = c("Participant", "Attentive:Participant"), progress = FALSE) /
        lmBF(y ~ Cell + Participant + Attentive:Participant, data = xm,
             whichRandom = c("Participant", "Attentive:Participant"), progress = FALSE)
  cm <- aggregate(y ~ Participant + Cell + Attentive, data = x, FUN = mean)
  w <- reshape(cm, idvar = c("Participant", "Cell"), timevar = "Attentive", direction = "wide")
  w <- w[complete.cases(w), ]
  pm <- aggregate(cbind(y.FALSE, y.TRUE) ~ Participant, data = w, FUN = mean)
  diffs <- pm$y.FALSE - pm$y.TRUE
  v4 <- ttestBF(x = diffs, mu = 0)
  delta <- quantile(as.numeric(posterior(v4, iterations = 20000, progress = FALSE)[, "delta"]),
                    c(.5, .025, .975))
  loo <- sapply(seq_along(diffs), function(i) extractBF(ttestBF(diffs[-i]))$bf)
  data.frame(subset = label, metric = m, n_trials = nrow(x), n_participants = length(diffs),
             inattentive = mean(pm$y.FALSE), attentive = mean(pm$y.TRUE), difference = mean(diffs),
             BF_V1_lab = bf(v1), BF_V2_config = bf(v2), BF_V3_per_participant = bf(v3),
             BF_V4_participant_level = bf(v4),
             delta_median = delta[1], delta_lo95 = delta[2], delta_hi95 = delta[3],
             V4_leave_one_out_min = min(loo), V4_leave_one_out_max = max(loo))
}

res <- do.call(rbind, lapply(SUBSETS, function(s)
  do.call(rbind, lapply(METRICS, function(m) run_metric(dat[dat$Subset == s, ], m, s)))))
rownames(res) <- NULL
write.csv(res, file.path(ROOT, "results", "bf_attentiveness.csv"), row.names = FALSE)
cat("\n=== Attentiveness effect (Inattentive - Attentive), by subset ===\n")
print(format(res, digits = 3), row.names = FALSE)

# --- Does the attentiveness effect differ between clean and path-differs trials? ----
# Subset is fixed by the gate configuration, so Cell already carries the Subset main effect;
# the test is the Attentive:Subset term.
inter <- do.call(rbind, lapply(METRICS[1:3], function(m) {
  x <- dat[is.finite(dat[[m]]), ]; x$y <- x[[m]]; x <- matched_cells(x)
  full <- lmBF(y ~ Attentive + Attentive:Subset + Cell + Participant, data = x, whichRandom = "Participant", progress = FALSE)
  main <- lmBF(y ~ Attentive + Cell + Participant, data = x, whichRandom = "Participant", progress = FALSE)
  null <- lmBF(y ~ Cell + Participant, data = x, whichRandom = "Participant", progress = FALSE)
  data.frame(metric = m, n_trials = nrow(x),
             BF_attentive_x_subset = bf(full / main), BF_attentive_all_trials = bf(main / null))
}))
write.csv(inter, file.path(ROOT, "results", "bf_interaction.csv"), row.names = FALSE)
cat("\n=== Attentiveness x subset (all trials, matched cells) ===\n")
print(format(inter, digits = 3), row.names = FALSE)
