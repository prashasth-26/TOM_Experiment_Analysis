"""
tom_model_recovery.py -- model recovery check for the ladder models (Task 4; Claude, Dec 1 2026)
================================================================================================
Run:    python code/tom_model_recovery.py before_agent_moves 40     (all at once; ~10 min on 4 cores)
        python code/tom_model_recovery.py after_agent_moves 40
In chunks (if a session limits run time):
        python code/tom_model_recovery.py run before_agent_moves 40 <start> <end>   (jobs start..end-1)
        python code/tom_model_recovery.py summarize before_agent_moves
Input:  the same 903-trial analysis set and model code as tom_choice_models.py (imported, not changed).
Output: results/model_recovery_<DECISION_TIME>.csv (one row per simulated data set) and printed tables.

Question: if a given model really generated the choices, would our comparison pick it?
For each generating model:
  1. Take its parameters fitted on all 11 participants (results/choice_models_params_*.csv).
  2. Simulate one choice per trial from its softmax probabilities, on the real trial list
     (same participants, configurations, start sides and attention conditions).
  3. Fit every model to the simulated choices with the same leave-one-participant-out
     cross-validation as the real analysis, and record which has the lowest summed held-out log loss.
Repeat N_SIMS times per generating model.

Attention-effect sensitivity: Mentalistic+ (code name "MPCAPlus") is also simulated with its
attention gap (lambda_inattentive - lambda_attentive) multiplied by 2, 4 and 8 around the same
mean, to see how large an attention effect this design can detect.

Limitation: every simulated participant shares one parameter set (no individual differences),
so recovery here is, if anything, easier than with real participants.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one math thread per worker, or the workers fight over cores
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tom_choice_models as tcm

GENERATORS = ["Baseline", "KPCA", "MPCA", "MPCAPlus", "SideCheck"]
ATTENTION_MULTIPLIERS = [2, 4, 8]          # extra Mentalistic+ runs with a larger attention gap
SEED = 2026


def fitted_params(decision_time):
    p = pd.read_csv(tcm.ROOT / "results" / f"choice_models_params_{decision_time}.csv")
    p = p[p.fit == "all 11 participants"].set_index("model")
    out = {}
    for m in tcm.MODELS:
        r = p.loc[m]
        k = tcm.N_PARAMS[m]
        out[m] = np.array([r.beta] + ([r["lambda"]] if k == 2 else []) +
                          ([r.lambda_attentive, r.lambda_inattentive] if k == 3 else []), float)
    return out


def one_sim(args):
    decision_time, generator, multiplier, theta, sim = args
    tcm.DECISION_TIME = decision_time
    X = tcm.build_design(tcm.load_trials())
    n = len(X["choice"])
    rng = np.random.default_rng([SEED, sim, GENERATORS.index(generator), int(multiplier)])
    p = tcm.choice_probs(generator, theta, X, np.arange(n))
    choice = np.minimum((p.cumsum(axis=1) < rng.random(n)[:, None]).sum(axis=1), 3)
    X = dict(X, choice=choice)
    held = {m: np.zeros(n) for m in tcm.MODELS}
    at_bound = {m: 0 for m in tcm.MODELS}       # folds where a lambda sits at its +-5 m bound
    for part in np.unique(X["participant"]):
        train = np.flatnonzero(X["participant"] != part)
        test = np.flatnonzero(X["participant"] == part)
        for m in tcm.MODELS:
            th = tcm.fit(m, X, train)
            at_bound[m] += int(np.any(np.abs(th[1:]) >= tcm.LAMBDA_BOUNDS[1] - 1e-3))
            held[m][test] = tcm.trial_log_loss(m, th, X, test)
    summed = {m: held[m].sum() for m in tcm.MODELS}
    per_part = pd.DataFrame({"P": X["participant"], **held}).groupby("P").mean()
    return dict(decision_time=decision_time, generator=generator, attention_multiplier=multiplier,
                sim=sim, winner=min(summed, key=summed.get),
                **{f"loglik_{m}": -summed[m] for m in tcm.MODELS},
                gain_MPCAPlus_over_MPCA=summed["MPCA"] - summed["MPCAPlus"],
                participants_MPCAPlus_better=int((per_part["MPCAPlus"] < per_part["MPCA"]).sum()),
                gain_MPCA_over_KPCA=summed["KPCA"] - summed["MPCA"],
                participants_MPCA_better=int((per_part["MPCA"] < per_part["KPCA"]).sum()),
                **{f"folds_lambda_at_bound_{m}": at_bound[m] for m in tcm.MODELS})


def build_jobs(decision_time, n_sims):
    theta = fitted_params(decision_time)
    jobs = [(decision_time, g, 1, theta[g], s) for g in GENERATORS for s in range(n_sims)]
    th = theta["MPCAPlus"]
    mean, half = (th[1] + th[2]) / 2, (th[2] - th[1]) / 2
    for k in ATTENTION_MULTIPLIERS:
        jobs += [(decision_time, "MPCAPlus", k, np.array([th[0], mean - k * half, mean + k * half]), s)
                 for s in range(n_sims)]
    return jobs, half


def run_slice(decision_time, n_sims, start, end):
    jobs, _ = build_jobs(decision_time, n_sims)
    with Pool() as pool:
        rows = pool.map(one_sim, jobs[start:end], chunksize=1)
    part = tcm.ROOT / "results" / f"model_recovery_{decision_time}_jobs{start:04d}-{end:04d}.csv"
    pd.DataFrame(rows).to_csv(part, index=False)
    print(f"{len(rows)} of {len(jobs)} jobs written to {part.name}")


def main(decision_time, n_sims):
    run_slice(decision_time, n_sims, 0, len(build_jobs(decision_time, n_sims)[0]))
    summarize(decision_time)


def summarize(decision_time):
    parts = sorted((tcm.ROOT / "results").glob(f"model_recovery_{decision_time}_jobs*.csv"))
    res = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates(
        ["generator", "attention_multiplier", "sim"])
    n_sims = int(res[res.attention_multiplier == 1].groupby("generator").size().min())
    th = fitted_params(decision_time)["MPCAPlus"]
    half = (th[2] - th[1]) / 2
    out = tcm.ROOT / "results" / f"model_recovery_{decision_time}.csv"
    res.to_csv(out, index=False)

    base = res[res.attention_multiplier == 1]
    conf = pd.crosstab(base.generator, base.winner, normalize="index").reindex(
        index=GENERATORS, columns=tcm.MODELS, fill_value=0).round(2)
    print(f"DECISION_TIME = {decision_time}; {n_sims} simulated data sets per generator; "
          "code name MPCAPlus = Mentalistic+")
    print("\nShare of simulations each model wins (rows = generating model)")
    print(conf.to_string())
    att = res[res.generator == "MPCAPlus"].groupby("attention_multiplier").agg(
        attention_gap_m=("sim", lambda s: np.nan),
        share_MPCAPlus_beats_MPCA=("gain_MPCAPlus_over_MPCA", lambda g: (g > 0).mean()),
        median_gain=("gain_MPCAPlus_over_MPCA", "median"),
        median_participants=("participants_MPCAPlus_better", "median"),
        share_with_bound_fold=("folds_lambda_at_bound_MPCAPlus", lambda b: (b > 0).mean()))
    att["attention_gap_m"] = [2 * k * half for k in att.index]
    mpca = base[base.generator == "MPCA"]
    print("\nCan the comparison detect attention? Data generated by Mentalistic+ with its fitted gap x multiplier")
    print(att.round(3).to_string())
    print(f"\nFalse alarm: data generated by MPCA (no attention effect): Mentalistic+ wins on summed held-out "
          f"log loss in {(mpca.gain_MPCAPlus_over_MPCA > 0).mean():.2f} of simulations; "
          f"median gain {mpca.gain_MPCAPlus_over_MPCA.median():.2f}")
    print("\nShare of simulated data sets with at least one fold where a lambda hit its bound, by fitted model")
    print(res[[f"folds_lambda_at_bound_{m}" for m in tcm.MODELS]].gt(0).mean().round(2).to_string())
    print(f"\nWrote {out}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run":
        run_slice(a[1], int(a[2]), int(a[3]), int(a[4]))
    elif a and a[0] == "summarize":
        summarize(a[1])
    else:
        main(a[0] if a else "before_agent_moves", int(a[1]) if len(a) > 1 else 40)
