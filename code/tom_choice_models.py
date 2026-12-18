"""
tom_choice_models.py -- the ladder of turnstile-choice models (Claude, Nov 29 2026)
==================================================================================
Run:    python code/tom_choice_models.py          (from anywhere inside the project)
Input:  data/trial_summary/df_analysis_set_D.csv  (the 903-trial analysis set, 11 participants,
        written by Section 0.7 of TOM_data_analysis_modeling.ipynb)
Output: results/choice_models_{summary,by_participant,params}_<DECISION_TIME>.csv, one set per
        decision time: before_agent_moves (the default) or after_agent_moves (pass it as the
        first argument: python code/tom_choice_models.py after_agent_moves); and printed tables.

What the models predict: which of the four turnstiles the participant walks through
(SubjectTChoice), on every trial.

The decision moment: about 1.2 s into the trial (measured; notebook Section N). At that
moment the agent is still standing at its start point, so every model may use only what
is visible then: which turnstiles are open, which lane the agent is standing in, and its
posture (phone or not). No model uses where the agent actually went (AgentTChoice) or
anything else that happens later in the trial.

Shared machinery. For each open turnstile i:
    utility_i = - distance_i  -  lambda * penalty_i
    P(choose i) = exp(beta * utility_i) / sum over open turnstiles of exp(beta * utility)
distance_i is the straight-line distance (m) from the participant's start to turnstile i.
penalty_i is how much the model expects the agent to use turnstile i (0 to 1).
lambda (m) is how much the participant avoids that turnstile; it may be negative (a
participant who prefers the agent's turnstile). beta sets how strictly people follow the
utilities. Closed turnstiles get probability 0.

The ladder (each rung adds one ingredient):
    Baseline      penalty 0: ignores the agent.                              params: beta
    RCA           identical to Baseline at the decision moment (the agent is still in its
                  own lane, not in the participant's way). Not fitted separately; listed
                  so the table shows the rung.
    KPCA          penalty 1 on the agent's own-lane turnstile (from position and motion
                  alone; never "notices" that it is closed).                 params: beta, lambda
    MPCA          mentalistic prediction (goal inference): penalty on the turnstile the agent
                  MUST use: its own if open, else the nearest open one (ties: see
                  TIE_RULE).                                                 params: beta, lambda
    MPCAPlus      Mentalistic+: MPCA with separate lambdas for an attentive and an inattentive
                  agent.                                       params: beta, lambda_att, lambda_inatt
    SideCheck     KPCA with separate lambdas for attentive and inattentive ("steer clear of
                  people on phones", no goal inference).       params: beta, lambda_att, lambda_inatt

Names: the code names match the paper. Before Dec 17, 2026 the code called MPCA "Teleological"
and MPCAPlus "MPCA"; results files written before then use those old names.

Comparison: leave-one-participant-out cross-validation. For each participant, fit every
model's parameters (maximum likelihood) on the other 10, then score the held-out
participant's trials by log loss = -log P(the turnstile they actually chose). Lower is
better. Scoring on unseen participants penalizes extra parameters automatically. No
p-values are computed.
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# --- PARAMETERS -------------------------------------------------------------
# What MPCA and MPCAPlus expect when two open turnstiles are equally near the
# agent's closed one (OOXO and XOXO with the participant on the left; OXOO and OXOX on the
# right). In the design the winner is fixed per scenario and differs by attention in 3 of 4.
#   "split"  : 0.5 penalty on each tied turnstile (nothing visible at 1.2 s says which one)
#   "config" : the destination the agent was actually programmed to take (information the
#              participant does not have at 1.2 s; for a sensitivity check only)
TIE_RULE = "split"            # decided Nov 29 (Prashasth): 50/50 at ties
# When the participant decides, relative to the agent starting to walk (median about 1.5 s):
#   "before_agent_moves" : about 1.2 s (the median commitment onset, Section N). Nothing about
#                          the agent's destination is visible yet; ties are 50/50 for every model.
#   "after_agent_moves"  : after the agent's first steps, before any switch (about 1.5-3.1 s).
#                          An ATTENTIVE agent whose turnstile is closed beelines to its destination,
#                          so its destination is visible from motion: KPCA, MPCA, MPCAPlus and
#                          SideCheck all expect it there. An INATTENTIVE agent is still walking toward
#                          its closed turnstile: KPCA sees only that (no open turnstile to avoid);
#                          MPCA and MPCAPlus expect the nearest open one (50/50 at ties).
DECISION_TIME = "before_agent_moves"    # <-- run both; Prashasth to approve
GATE_X = [-1.655, -0.405, 0.845, 2.095]   # turnstile x positions (m), as in Group 5
TURNSTILE_Z = 5.5                          # participant starts at z = 0
BETA_BOUNDS, LAMBDA_BOUNDS = (0.0, 200.0), (-5.0, 5.0)
# Tie destinations in the design (verified Nov 29 against agent trajectories and the
# SceneEvents log): (T_Config, subject_lane, Attentive) -> turnstile the agent takes.
CONFIG_TIE_DESTINATION = {
    ("OOXO", 1, True): 1, ("OOXO", 1, False): 1,
    ("XOXO", 1, True): 3, ("XOXO", 1, False): 1,
    ("OXOO", 2, True): 2, ("OXOO", 2, False): 0,
    ("OXOX", 2, True): 2, ("OXOX", 2, False): 0,
}
# ----------------------------------------------------------------------------

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "code").is_dir() and (p / "data").is_dir())
MODELS = ["Baseline", "KPCA", "MPCA", "MPCAPlus", "SideCheck"]
N_PARAMS = {"Baseline": 1, "KPCA": 2, "MPCA": 2, "MPCAPlus": 3, "SideCheck": 3}


def as_bool(s):
    return s.astype(str).isin(["True", "TRUE", "true", "1", "1.0"])


def load_trials():
    d = pd.read_csv(ROOT / "data" / "trial_summary" / "df_analysis_set_D.csv")
    d = d.sort_values(["Participant", "RunOrder"]).reset_index(drop=True)
    for c in ["T0_open", "T1_open", "T2_open", "T3_open", "Attentive", "AgentGateOpen"]:
        d[c] = as_bool(d[c])
    return d


def build_design(d):
    """Per-trial arrays every model needs. Nothing here reads what happened after 1.2 s."""
    n = len(d)
    is_open = d[["T0_open", "T1_open", "T2_open", "T3_open"]].to_numpy(bool)
    s_lane = d.subject_lane.to_numpy(int)
    a_lane = d.agent_lane.to_numpy(int)
    gx = np.array(GATE_X)
    dist = np.sqrt((gx[None, :] - gx[s_lane][:, None]) ** 2 + TURNSTILE_Z ** 2)

    pen_kin = np.zeros((n, 4))                    # KPCA: the agent's own-lane turnstile
    pen_kin[np.arange(n), a_lane] = 1.0

    pen_goal = np.zeros((n, 4))                   # MPCA (goal inference): the turnstile it must use
    is_tie = np.zeros(n, bool)
    for t in range(n):
        if is_open[t, a_lane[t]]:
            pen_goal[t, a_lane[t]] = 1.0
            continue
        opens = np.flatnonzero(is_open[t])
        gap = np.abs(opens - a_lane[t])
        nearest = opens[gap == gap.min()]
        if len(nearest) == 1:
            pen_goal[t, nearest[0]] = 1.0
        else:
            is_tie[t] = True
            if TIE_RULE == "split":
                pen_goal[t, nearest] = 1.0 / len(nearest)
            elif TIE_RULE == "config":
                key = (d.T_Config.iat[t], s_lane[t], bool(d.Attentive.iat[t]))
                pen_goal[t, CONFIG_TIE_DESTINATION[key]] = 1.0
            else:
                raise ValueError(f"unknown TIE_RULE {TIE_RULE!r}")

    if DECISION_TIME == "after_agent_moves":
        # attentive agent, own turnstile closed: its beeline shows where it is going. That is
        # motion, so every model that sees motion gets it (not MPCAPlus alone).
        for t in np.flatnonzero(d.Attentive.to_numpy(bool) & ~is_open[np.arange(n), a_lane]):
            dest = np.zeros(4)
            if is_tie[t]:
                dest[CONFIG_TIE_DESTINATION[(d.T_Config.iat[t], s_lane[t], True)]] = 1.0
            else:
                dest = (pen_goal[t] > 0).astype(float)
            pen_kin[t] = dest
            pen_goal[t] = dest
    elif DECISION_TIME != "before_agent_moves":
        raise ValueError(f"unknown DECISION_TIME {DECISION_TIME!r}")

    choice = d.SubjectTChoice.to_numpy(int)
    assert is_open[np.arange(n), choice].all(), "a recorded choice is a closed turnstile"
    return dict(is_open=is_open, dist=dist, pen_kin=pen_kin, pen_goal=pen_goal,
                attentive=d.Attentive.to_numpy(bool), choice=choice, is_tie=is_tie,
                participant=d.Participant.to_numpy(int),
                agent_gate_open=d.AgentGateOpen.to_numpy(bool))


def choice_probs(model, theta, X, idx):
    """P(choose each turnstile) on trials idx, for one model and parameter vector theta."""
    beta = theta[0]
    dist, is_open = X["dist"][idx], X["is_open"][idx]
    if model == "Baseline":
        penalty = np.zeros_like(dist)
    elif model in ("KPCA", "MPCA"):
        pen = X["pen_kin"] if model == "KPCA" else X["pen_goal"]
        penalty = theta[1] * pen[idx]
    elif model in ("MPCAPlus", "SideCheck"):
        pen = X["pen_goal"] if model == "MPCAPlus" else X["pen_kin"]
        lam = np.where(X["attentive"][idx], theta[1], theta[2])
        penalty = lam[:, None] * pen[idx]
    else:
        raise ValueError(model)
    logits = np.where(is_open, beta * (-dist - penalty), -np.inf)
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def trial_log_loss(model, theta, X, idx):
    p = choice_probs(model, theta, X, idx)
    return -np.log(np.clip(p[np.arange(len(idx)), X["choice"][idx]], 1e-300, None))


def fit(model, X, idx):
    """Maximum-likelihood parameters on trials idx; several starting points, best kept."""
    k = N_PARAMS[model]
    bounds = [BETA_BOUNDS] + [LAMBDA_BOUNDS] * (k - 1)
    starts = itertools.product([1.0, 5.0, 20.0], *([[-1.0, 0.0, 1.0]] * (k - 1)))
    best = None
    for x0 in starts:
        r = minimize(lambda th: trial_log_loss(model, th, X, idx).sum(), np.array(x0, float),
                     method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def run():
    d = load_trials()
    X = build_design(d)
    parts = np.unique(X["participant"])
    n_open = X["is_open"].sum(axis=1)
    chance = np.log(n_open)                     # log loss of guessing among open turnstiles

    held_out = {m: np.full(len(d), np.nan) for m in MODELS}
    param_rows = []
    for p in parts:                             # leave-one-participant-out
        train, test = np.flatnonzero(X["participant"] != p), np.flatnonzero(X["participant"] == p)
        for m in MODELS:
            th = fit(m, X, train)
            held_out[m][test] = trial_log_loss(m, th, X, test)
            param_rows.append({"held_out": p, "model": m, **{f"theta{i}": v for i, v in enumerate(th)}})
    full_fit = {m: fit(m, X, np.arange(len(d))) for m in MODELS}

    subsets = {
        "all trials": np.ones(len(d), bool),
        "agent's turnstile open": X["agent_gate_open"],
        "agent's turnstile closed": ~X["agent_gate_open"],
        "  closed, single nearest": ~X["agent_gate_open"] & ~X["is_tie"],
        "  closed, tie layouts": X["is_tie"],
    }
    rows = []
    for name, mask in subsets.items():
        row = {"subset": name.strip(), "n_trials": int(mask.sum()), "chance": chance[mask].mean()}
        row.update({m: held_out[m][mask].mean() for m in MODELS})
        rows.append(row)
    summary = pd.DataFrame(rows)

    by_p = pd.DataFrame({"Participant": X["participant"], "agent_gate_open": X["agent_gate_open"],
                         "is_tie": X["is_tie"], **held_out})
    per_part = by_p.groupby("Participant")[MODELS].mean()
    per_part_closed = by_p[~by_p.agent_gate_open].groupby("Participant")[MODELS].mean()
    pairs = [("KPCA", "Baseline"), ("MPCA", "KPCA"), ("MPCAPlus", "MPCA"),
             ("SideCheck", "KPCA"), ("MPCAPlus", "SideCheck")]
    counts = pd.DataFrame([{
        "comparison": f"{a} better than {b}",
        "participants (all trials)": f"{int((per_part[a] < per_part[b]).sum())} of {len(per_part)}",
        "participants (agent's turnstile closed)":
            f"{int((per_part_closed[a] < per_part_closed[b]).sum())} of {len(per_part_closed)}",
        "summed log-likelihood gain, all trials": float((by_p[b] - by_p[a]).sum()),
    } for a, b in pairs])

    params = pd.DataFrame([{"model": m, "beta": th[0],
                            **({"lambda": th[1]} if N_PARAMS[m] == 2 else {}),
                            **({"lambda_attentive": th[1], "lambda_inattentive": th[2]}
                               if N_PARAMS[m] == 3 else {})}
                           for m, th in full_fit.items()])

    out = ROOT / "results"; out.mkdir(exist_ok=True)
    summary.to_csv(out / f"choice_models_summary_{DECISION_TIME}.csv", index=False)
    per_part.reset_index().to_csv(out / f"choice_models_by_participant_{DECISION_TIME}.csv", index=False)
    pd.concat([params.assign(fit="all 11 participants"),
               pd.DataFrame(param_rows).assign(fit="CV fold")]).to_csv(
        out / f"choice_models_params_{DECISION_TIME}.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"DECISION_TIME = {DECISION_TIME!r}; TIE_RULE = {TIE_RULE!r}; {len(d)} trials, {len(parts)} participants; "
          "RCA = Baseline at the decision moment (not fitted separately)\n")
    print("Held-out mean log loss (lower is better; 'chance' = guessing among open turnstiles)")
    print(summary.round(4).to_string(index=False))
    print("\nPer participant: how many of 11 have lower held-out log loss for the first model")
    print(counts.round(2).to_string(index=False))
    print("\nParameters fitted on all 11 participants (for interpretation only)")
    print(params.round(3).to_string(index=False))
    return summary, counts, params


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        DECISION_TIME = sys.argv[1]
    run()
