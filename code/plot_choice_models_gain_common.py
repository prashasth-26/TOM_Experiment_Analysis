"""
plot_choice_models_gain_common.py -- per-participant log-likelihood gain on shared trial types (Claude, Dec 2 2026)
Run:    python code/plot_choice_models_gain_common.py
Input:  data/trial_summary/df_analysis_set_D.csv and the model code in tom_choice_models.py (imported, not changed).
Output: figures/choice_models/pp_gain_common_{before,after}_agent_moves.png
        (the companion to pp_gain_*.png from plot_choice_models_by_participant.py, which sums over all trials)

Why: P10-P13 have 6 trials that P1-P6 and P9 lost to the wrong-speed removal (inattentive OOXX-AS,
OOXX-SA and OXOO-AS), 4 of them with the agent's turnstile closed, where MPCA gains most. Summed over
all trials, those 6 trials make P10-P13 look like they gain more from goal inference. Here each
participant's gain is summed only over trial types (configuration x start side x attention) that all
11 participants have. The models are fitted exactly as in tom_choice_models.py, on all 903 trials,
with leave-one-participant-out cross-validation; only the summing is restricted.
Names: code names match the paper: "MPCA" = goal inference, "MPCAPlus" = Mentalistic+.
       (Before Dec 17, 2026 the code called them "Teleological" and "MPCA"; older results files
       use those names.) RCA = Baseline at the decision moment.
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

CODES = ["Baseline", "KPCA", "MPCA", "MPCAPlus"]
RUNGS = [("KPCA over Baseline", "Baseline", "KPCA"), ("MPCA over KPCA", "KPCA", "MPCA"),
         ("Mentalistic+ over MPCA", "MPCA", "MPCAPlus")]
TITLES = {"before_agent_moves": "Before the agent moves", "after_agent_moves": "After the agent's first steps"}
OUT = tcm.ROOT / "figures" / "choice_models"
plt.rcParams["font.size"] = 13

for t, title in TITLES.items():
    tcm.DECISION_TIME = t
    d = tcm.load_trials()
    X = tcm.build_design(d)
    n = len(d)
    held = {c: np.full(n, np.nan) for c in CODES}
    for p in np.unique(X["participant"]):
        train = np.flatnonzero(X["participant"] != p)
        test = np.flatnonzero(X["participant"] == p)
        for c in CODES:
            held[c][test] = tcm.trial_log_loss(c, tcm.fit(c, X, train), X, test)
    h = pd.DataFrame({"P": X["participant"], **held})
    ref = pd.read_csv(tcm.ROOT / "results" / f"choice_models_by_participant_{t}.csv").set_index("Participant")
    assert np.allclose(h.groupby("P")[CODES].mean().values, ref[CODES].values, atol=1e-6), \
        "does not match tom_choice_models.py"

    # trial types every participant has
    side = np.where(tcm.as_bool(d.SubjectLeft), "SA", "AS")
    h["type"] = d.T_Config.values + "-" + side + np.where(X["attentive"], "-att", "-inatt")
    n_parts = h.P.nunique()
    shared = h.groupby("type").P.nunique().loc[lambda s: s == n_parts].index
    dropped = sorted(set(h.type) - set(shared))
    hc = h[h.type.isin(shared)]
    counts = hc.groupby("P").size()

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, (lab, worse, better) in zip(axes, RUNGS):
        g = (hc[worse] - hc[better]).groupby(hc.P).sum()
        ax.bar([f"P{p}" for p in g.index], g.values)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title(f"{lab}: total {g.sum():+.1f}, positive for {int((g > 0).sum())} of {len(g)}", fontsize=13)
        ax.set_ylabel("Log-lik. gain")
    fig.suptitle(f"{title}\nSummed held-out log-likelihood gain per participant, trial types all participants have "
                 f"({len(hc)} of {n} trials)", fontsize=13)
    fig.tight_layout()
    out = OUT / f"pp_gain_common_{t}.png"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out.relative_to(tcm.ROOT))
    print(f"  trial types left out: {', '.join(dropped)}")
    print(f"  trials per participant: {counts.min()}-{counts.max()} "
          f"({', '.join(f'P{p}: {c}' for p, c in counts.items() if c != counts.max()) or 'all equal'})")
    for lab, worse, better in RUNGS:
        g = (hc[worse] - hc[better]).groupby(hc.P).sum()
        print(f"  {lab}: " + ", ".join(f"P{p} {v:+.2f}" for p, v in g.items()))
