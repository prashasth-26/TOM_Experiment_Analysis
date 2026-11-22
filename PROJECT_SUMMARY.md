# VR Turnstile Theory-of-Mind Study: Setup, State of the Analysis, Problems, Next Steps

*RuCCS, Prof. Feldman. Revised Nov 11, 2026. Every number below was recomputed from the trial-summary
files for P1-P6 and P9-P11 and from the notebook code. Items marked (notes) come from lab notes and
cannot be checked against the data.*

---

## 1. Background and setup

**Question.** When a person walks through a turnstile past a virtual agent, which navigation model best describes their behavior?

| Model | Avoids collisions? | Predicts agents' future motion? | Uses mental states? |
|---|---|---|---|
| Baseline (BL) | no | no | no |
| Reactive CA (RCA) | yes | no | no |
| Kinematic predictive CA (KPCA) | yes | yes, from observable motion (velocity, orientation, acceleration) | no |
| Mentalistic predictive CA (MPCA) | yes | yes | yes, including non-observable states |

The attentive / inattentive (head up vs. looking at a phone) manipulation is the main MPCA test. If behavior depends on whether the agent is looking at a phone, in otherwise identical trials, the navigator is probably attributing mental states.

**Apparatus (notes).** Unity 6 (6000.3.9f1), URP, OpenXR, VIVE Focus Vision, Eye-LEAN toolkit for eye tracking.

**Layout.** Four turnstile gates T0-T3 at Z = 5.5 m, lane centers X = -1.655, -0.405, 0.845, 2.095. *Gate and turnstile mean the same thing in the code and in these notes.*
- `SubjectLeft = True`: subject starts at T1, agent at T2 ("SA"). `False`: subject at T2, agent at T1 ("AS").
- `T_Config` is a 4-character string, X = closed, O = open (e.g. XOOX = T1 and T2 open).
- `SubjectTChoice` is the gate the subject actually walked through. `SubjectGateOpen` is whether the gate directly in front of them was open; `AgentGateOpen` is the same for the agent. Both flags are derived from `SubjectLeft` and the `T0_open`..`T3_open` columns.

**Feint rule (the correct design).** The agent feints toward its own closed gate only if it is **inattentive AND its direct gate is closed**. All nine analyzed participants match this rule with zero exceptions.

**Zones.** Zone A and Zone B are split by the *agent's* Z position. On a feint trial the split is that trial's measured feint Z (if it is within 2 SD of the participant's mean feint Z). On every other trial it is the participant's mean feint Z. The pooled mean feint Z is 3.05 m.

**Derived choice measures.**
- `signed_shift = (SubjectTChoice - own_lane) * (+1 if SubjectLeft else -1)`, with own lane = 1 if SubjectLeft else 2. It is -1 for away from the agent, 0 for own lane, +1 for into the agent's lane, +2 for past the agent. It uses only `SubjectLeft` and `SubjectTChoice` and is asymmetric (only one lane of "away" exists).
- `chose_direct` is staying in one's own lane. `voluntary_deviation` is leaving it when the own gate was open. `forced_move` is moving because the own gate was closed.

**Participants.** P1-P6 and P9-P11 are analyzed: 9 people, 820 attempted trials, 741 after exclusions. **P7 and P8 are excluded**: they received a build in which the agent feints whenever its gate is closed, regardless of attentiveness. Their files are kept under `data/excluded_P7_P8/` and `figures/excluded_P7_P8/`.

**Pipeline.**
1. Unity writes per-participant `EyeTracking*.csv` files (100+ MB each) and a `SceneEvents.csv` sidecar, now in `data/raw/`.
2. `code/TOM_trial_csv_generator.ipynb` turns them into `data/trial_summary/df_trial_summary_P*.csv` (with `MAKE_CSV = True`) and trajectory plots in `figures/plots/` (with `MAKE_PLOTS = True`). Rows are in the order the trials ran (`RunOrder`); see Problem 7.
3. `code/TOM_data_analysis_modeling.ipynb` pools the summaries (Section 0), builds the analysis frame `D`, and runs the checks, figures and models (Sections A-J). `code/ToM_Analysis.R` reads the pooled CSV by absolute path.

---

## 2. Where the analysis stands

**Exclusions (Section 0).** Failed trials are dropped (36 of 820, 4.4%), as is one empty row (P3, trial 18). The 43 trials run at the wrong agent speed are dropped by default (Problem 6).

**Cell matching.** Attentive and inattentive trials are compared within each (T_Config, SubjectLeft) cell, averaged per participant, cells weighted equally, using only cells that exist under both conditions (`MATCH_CELLS = True`).

**What holds up** (participant-level paired t-tests, n = 9, uncorrected):
- *Pre-feint walking speed* is slightly higher with the phone agent in clean cells: 0.848 vs 0.827, p = .069, 8 of 9 participants.
- *Staying in one's own lane* is more common with the phone agent: all trials 40.9% vs 35.4%, p = .011, 8/9. Equivalently, with the own gate open, voluntary deviation is 33% (phone) vs 42% (head up), p = .011, 8/9. Most of this comes from cells where the agent's own gate is closed, where the agent's path differs. In clean cells it is 17% vs 24%, p = .071, 6/9, with the direction varying across gate patterns.
- *Gaze to the agent*, XOOX only (nothing forced, no feint): 2.26% vs 5.60% of frames, p = .029, 6/9. Weak elsewhere.

**Revised: "a wider berth for the phone-using agent."** In raw pooled trials, subjects entered the agent's side in about 8% of phone trials vs 17% of head-up trials. Most of that gap was a composition artifact (Problems 1 and 6). After cell matching it shrinks to 7.9% vs 10.5% (p = .035, 6/9). In clean cells it is absent (p = .35). What remains sits in confounded cells, so it should not be presented as an MPCA effect.

**Failed trials.** The failure rate depends on how many gates are open, not on attentiveness:

| Open gates | Failure rate |
|---|---|
| 1 | 30.8% (OXXX alone: 52.6%) |
| 2 | 4.2% |
| 3 | 0.3% |
| 4 | 0% |

Reasons: IllegalCrossThenExit 18, TimePressure 13, AgentCollision 4, IllegalCross:Tailgate 1.

**Models (BL / RCA / KPCA / MPCA).** Softmax utilities with parameters (beta, lambda_avoid), scored by log loss with leave-one-participant-out cross-validation. Preliminary and **not trustworthy yet** (Problem 9).

---

## 3. Problems with the approach

### Design
1. **The design is not fully crossed.**
   - OXXX, XOXX, XXOX and XXXO (one open gate, subject starting at T2) were run only with an attentive agent, one trial per participant each. The choice is forced in all four.
   - Inattentive OOOO exists for only five participants (P4, P5, P6, P10, P11).
   - Raw pooled comparisons of choice are therefore invalid. Cell matching is a workaround, not a fix.
2. **The feint rule ties attentiveness to the agent's path.** In cells where the agent's gate is closed, the inattentive agent feints and the attentive one does not, so the trajectories differ by construction. Only the 455 trials with the agent's gate open (286 have it closed) have identical agent motion, and even those need caution because of Problem 3.
3. **Head orientation is observable.** A KPCA model that reads head pose can tell a head-up agent from a head-down one. A difference in clean cells therefore does not by itself show mental-state attribution: the phone changes the agent's observable appearance as well as its presumed mental state.
4. **Very few trials per cell.** Each participant has one or two trials per gate pattern × start side × attention condition. Per-cell estimates are close to all-or-nothing.
5. **OOOO is confounded with block and time.** It appears only in Block 1A and in "Block 3: OOOO", so it is a poor baseline. XOOX (72 trials, clean, Blocks 1B and 2) is the usable baseline.

### Data collection and integrity
6. **43 trials ran at agent speed 1.00 instead of 1.20.**
   - Six per participant for P1-P6 and P9, plus one failed attempt for P4. P10 and P11 are clean (the cause was found and fixed between P9 and P10).
   - All 43 are inattentive: 29 in OOXX and 14 in OXOO.
   - Dropping them removes inattentive OOXX trials, which biases pooled comparisons (see Problem 1).
7. **`TrialNumber` does not give the order for repeated trials. Fixed in the generator.** Unity numbers each repeat after the last programmed trial (87, 88, ...) in the order trials failed, not the order they ran. `TrialIndexInBlock` keeps the original trial number, and the first frame of each trial gives the true order. The generator now sorts rows by that order and adds `RunOrder` (1, 2, 3... in the order attempts ran) and `IsRepeat`. `TrialNumber` itself is unchanged, so merges on it still work. Checked for all 11 participants: every non-repeat stays in order, and the CSV values are otherwise identical to the previous files.
   - The `TrialRestart` / `TrialRequeue` details below are kept for reference; the fix does not need `insertAt`.
   - `TrialRestart.trial` is the running position that failed. `TrialRequeue.slot` is the 0-indexed original slot.
   - They agree (`trial = slot + 1`) for 26 of 36 failures, the first-attempt failures. When a repeat fails again, `trial` is the repeat's running position while `slot` still names the original. For example, P5's original trials 6 and 78 failed 4 and 5 times in total.
8. **Missing values.**
   - `AgentTChoice` is missing on 11 non-failed trials (P3 1; P4, P5, P6, P10 and P11 2 each).
   - Four columns (`agentBehavior`, `agentTargetGate`, `agentDecoyGate`, `agentSwitchAtFraction`) exist only for P10 and P11.
   - Earlier `.astype(bool)` calls on gate columns may have silently turned missing values into True.

### Measurement and statistics
9. **The models are leaky.** `U_RCA`, `U_KPCA` and `U_MPCA` all use `AgentTChoice`, the agent's *final* gate. On feint trials that is outcome information an observer would not have at decision time; in `U_KPCA` and `U_MPCA` it directly sets the predicted collision gate. The cross-validated log losses should not be compared yet.
10. **n = 9 with several dozen uncorrected tests.** The H1 table alone tests about 14 metrics in each of 5 subsets. Few of the reported p-values would survive a correction.
11. **Cohen's d_z is inflated here.** Participants show nearly identical small shifts, so the SD of the differences is tiny. Read d_z next to the raw difference and the same-direction count. Paired t-tests on participant means also ignore that each mean comes from a handful of trials; a mixed-effects logistic model or a within-participant permutation test fits better.
12. **`signed_shift` is asymmetric.** Its "away" values depend on whether the far gate is open, and its mean hides the difference between going away and going past.
13. **Gaze (notes).** Gaze to the agent may be affected by an invisible agent collider (a vergence problem; Kuba is investigating). Zone B measures are also confounded by the feint itself.
14. **Choice is not a stable participant trait.** Participant means are stable for speed but not for choice: the between/within SD ratio is 0.57 for speed and 0.04 for entering the agent's side. Choice therefore needs within-participant contrasts.

### Code, repository and process
15. **Landmine cell (modeling notebook, Group 2).**
    - `all_participants[all_participants['Z_component_of_feint'] >= 1.2]` keeps only feint trials (820 -> 144 rows). The next cell writes that frame over `df_trial_summary_all_participants_cleaned.csv`.
    - It also causes the pre-existing errors in the Bayesian cells further down ("y cannot be an empty list", "The term 'Feint' is constant").
    - A warning sits above it; the cell is unedited.
16. **Other pre-existing errors**, present before and after the reorganization:
    - Modeling notebook: one cell raises `KeyError: 'P_KPCA_phase1_T0'`.
    - Generator: the cell containing only `error here`, and the tutorial-straightness cell (its filter has an operator-precedence bug).
    - Three exploratory cells in the modeling notebook still use `participants_to_use = [1, 2, 3, 4, 5, 6]`.
17. **The GitHub repository is far behind and holds data.**
    - The last commit and push were on July 29. Everything since (P9-P11, Sections A-J) is uncommitted.
    - That commit force-added `df_trial_summary_P1`-`P8.csv`, so trial-level participant data is in the repository history on GitHub (private repo). Untracking it now does not remove it from history.
    - A leftover lock file from that push (`.git/refs/remotes/origin/main.lock`) makes git report `origin/main` as gone and would block `git fetch`; `reorganize.py` removes it.
18. **The repository lives in iCloud Drive.** Desktop is synced, and iCloud has been evicting files inside `.git/objects` to the cloud (three objects were cloud-only during this check). Git expects every object to be on disk; an eviction during a git command can fail or, in the worst case, corrupt the repository. `git fsck` passes today.
19. **Notebooks are committed with outputs.** The modeling notebook is 3.7 MB, mostly figures, which bloats history and makes diffs unreadable.
20. **Open items (notes).**
    - The YAML has an `Approach` parameter (Straight / Turn) that could not be located in the code; it is probably a C# enum.
    - The consent form does not mention eye tracking, and there is no debrief language.

---

## 4. Next steps (in suggested order)

1. **Commit and push the reorganization.** Code is in `code/`, config in `config/`, data in `data/` and figures in `figures/` (P7/P8 in `excluded_P7_P8/`); `.gitignore` tracks only code, config and docs.
2. **Done: the project now lives in `~/Projects/`, outside iCloud.** GitHub is the backup for code; keep data backed up separately.
3. **Fix the design for any further participants.**
   - Run the single-open-gate patterns and OOOO in both conditions, balanced across blocks.
   - Confirm agent speed 1.20 at spawn.
   - Record agent speed and a build/YAML identifier in every trial CSV.
4. **Repair the data pipeline.**
   - Fix the `.astype(bool)` risks.
   - Update the participant file lists for new participants.
5. **Refine the models (analyses 7 and 8) once the proposal is approved.** Remove the `AgentTChoice` leak, restrict utilities to information available at decision time, and compare fit within cells rather than on pooled trials.
6. **Replace the paired t-tests on 9 participant means with a trial-level mixed model.** Use a random intercept per participant, cell as a fixed effect and attentiveness as the effect of interest (or a permutation test). Decide in advance which few contrasts count, for example XOOX gaze and clean-cell speed.
7. **Use XOOX as a per-participant baseline** for speed, gaze and path straightness (each value minus the participant's own XOOX value), not OOOO.
8. **Consider a design addition that separates KPCA from MPCA.** For example, vary the observable cue (head orientation, phone visible) independently of the inferred attention state, so that a head-pose-reading kinematic model and a mental-state model predict different behavior.
9. **Housekeeping.** Install `nbstripout` so notebook outputs are not committed. Resolve the `Approach` parameter. Update the consent form and add a debrief.

---

## 5. Decisions only you can make
- Whether to purge the July participant CSVs from git history (requires rewriting history and a force-push), or accept them in a private repository.
- Whether to version the small trial-summary CSVs later (the `.gitignore` has a commented-out block for exactly that).
- Whether to collect more participants under a corrected, fully crossed design before drawing conclusions.
