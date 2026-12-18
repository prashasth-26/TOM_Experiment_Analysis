"""
plot_choice_models_by_participant.py -- participant-level views of the four ladder models (Claude, Dec 2 2026)
Run:    python code/plot_choice_models_by_participant.py
Input:  data/trial_summary/df_analysis_set_D.csv and the model code in tom_choice_models.py (imported, not changed).
        Recomputes each trial's held-out (leave-one-participant-out) log loss with the same procedure as
        tom_choice_models.py and checks it against results/choice_models_by_participant_*.csv first.
Output: figures/choice_models/pp_*_{before,after}_agent_moves.png
Names:  code names match the paper: "MPCA" = goal inference, "MPCAPlus" = Mentalistic+.
        (Before Dec 17, 2026 the code called them "Teleological" and "MPCA"; older results files
        use those names.) RCA = Baseline at the decision moment.
Figures (one of each per decision time):
  pp_logloss  each participant's mean held-out log loss under each model, one line per participant;
              left: all 903 trials; right: the 356 trials where the agent's turnstile is closed
  pp_scatter  head to head, one dot per participant: KPCA vs MPCA, and MPCA vs Mentalistic+
              (the dashed diagonal = no difference; below it = the second model predicts better)
  pp_gain     each participant's summed held-out log-likelihood gain for each rung of the ladder
Not plotted, and why:
  - Parameters fitted to each participant alone: with ~80 trials each, lambda runs to its 5 m bound for
    10 of 11 participants (they never chose the agent's goal turnstile in some condition), so the values
    carry no information.
  - Each participant's rate of walking through the agent's goal turnstile, attentive vs inattentive
    (non-tie trials, cells seen in both conditions): it happened once in 647 trials (P1, inattentive), so
    every participant sits at or near 0% in both conditions. Choice leaves no room for an attention
    effect outside the tie configurations.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tom_choice_models as tcm

LADDER = [("Baseline\n= RCA", "Baseline"), ("KPCA", "KPCA"), ("MPCA", "MPCA"), ("Mentalistic+", "MPCAPlus")]
CODES = [c for _, c in LADDER]
LABELS = [l for l, _ in LADDER]
NAME = {c: l.replace("\n", " ") for l, c in LADDER}
TITLES = {"before_agent_moves": "Before the agent moves", "after_agent_moves": "After the agent's first steps"}
OUT = tcm.ROOT / "figures" / "choice_models"
plt.rcParams["font.size"] = 13


def held_out(X):
    """Held-out log loss per trial for the four ladder models (leave-one-participant-out)."""
    n = len(X["choice"])
    held = {c: np.full(n, np.nan) for c in CODES}
    for p in np.unique(X["participant"]):
        train = np.flatnonzero(X["participant"] != p)
        test = np.flatnonzero(X["participant"] == p)
        for c in CODES:
            held[c][test] = tcm.trial_log_loss(c, tcm.fit(c, X, train), X, test)
    return pd.DataFrame({"P": X["participant"], "closed": ~X["agent_gate_open"], **held})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(tcm.ROOT))


for t, title in TITLES.items():
    tcm.DECISION_TIME = t
    X = tcm.build_design(tcm.load_trials())
    h = held_out(X)
    pp = h.groupby("P")[CODES].mean()
    ref = pd.read_csv(tcm.ROOT / "results" / f"choice_models_by_participant_{t}.csv").set_index("Participant")
    assert np.allclose(pp.values, ref.loc[pp.index, CODES].values, atol=1e-6), "does not match tom_choice_models.py"
    pp_closed = h[h.closed].groupby("P")[CODES].mean()

    # 1. one line per participant across the ladder
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, data, sub in zip(axes, [pp, pp_closed],
                             [f"All trials ({len(h)})", f"Agent's turnstile closed ({int(h.closed.sum())})"]):
        for i, (p, row) in enumerate(data.iterrows()):
            ax.plot(LABELS, row[CODES].values, marker="o", linestyle="-" if i < 10 else "--", label=f"P{p}")
        ax.set_title(sub)
    axes[0].set_ylabel("Mean held-out log loss (lower is better)")
    axes[1].legend(title="Participant", loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=11)
    fig.suptitle(title)
    save(fig, f"pp_logloss_{t}.png")

    # 2. head to head, one dot per participant
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    for ax, (a, b) in zip(axes, [("KPCA", "MPCA"), ("MPCA", "MPCAPlus")]):
        ax.scatter(pp[a], pp[b])
        for p in pp.index:
            ax.annotate(f"P{p}", (pp.loc[p, a], pp.loc[p, b]), textcoords="offset points", xytext=(4, 4), fontsize=10)
        lo, hi = min(pp[a].min(), pp[b].min()) * 0.9, max(pp[a].max(), pp[b].max()) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"{NAME[a]}: mean held-out log loss")
        ax.set_ylabel(f"{NAME[b]}: mean held-out log loss")
        ax.set_title(f"{NAME[b]} better for {int((pp[b] < pp[a]).sum())} of {len(pp)} (below the line)", fontsize=13)
    fig.suptitle(title)
    save(fig, f"pp_scatter_{t}.png")

    # 3. summed log-likelihood gain per participant, each rung
    rungs = [("KPCA over Baseline", "Baseline", "KPCA"), ("MPCA over KPCA", "KPCA", "MPCA"),
             ("Mentalistic+ over MPCA", "MPCA", "MPCAPlus")]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, (lab, worse, better) in zip(axes, rungs):
        g = (h[worse] - h[better]).groupby(h.P).sum()
        ax.bar([f"P{p}" for p in g.index], g.values)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title(f"{lab}: total {g.sum():+.1f}, positive for {int((g > 0).sum())} of {len(g)}", fontsize=13)
        ax.set_ylabel("Log-lik. gain")
    fig.suptitle(f"{title}\nSummed held-out log-likelihood gain per participant (above 0 = the richer model wins)")
    save(fig, f"pp_gain_{t}.png")


