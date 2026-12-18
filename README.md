# Theory of Mind in social wayfinding: VR turnstile study (analysis pipeline)

Analysis code for a virtual-reality experiment run at the Rutgers Center for Cognitive Science (RuCCS),
in Prof. Jacob Feldman's lab. Participants physically walk through a virtual subway station toward a
row of four turnstiles, some open and some closed, while a virtual agent walks toward the turnstiles in
the adjacent lane. The agent is either **attentive** (head up) or **inattentive** (head down, looking at
a phone). The question is whether navigators predict the agent's path by inferring its goal, a form of
Theory of Mind, rather than from its visible motion alone.

This repository turns the headset's frame-by-frame logs into trial-by-trial tables, trajectory
animations, Bayes-factor tests and a set of computational models of turnstile choice.

Participant data is not included, apart from a small public sample from two participants (P10 and P11)
in `sample_data/`. See [Try it on the sample data](#try-it-on-the-sample-data) below.

---

## Results so far (11 participants)

These are preliminary results from 11 participants (903 analyzed trials). A reanalysis on participants
who all ran the corrected trial definitions is in progress.

**Turnstile choice is best predicted by goal inference (MPCA).** Each model was fit to participants'
turnstile choices and scored on held-out participants (leave-one-participant-out cross-validation).
The numbers are mean **held-out log loss** (lower is better). This is a measure of predictive accuracy,
**not a Bayes factor**.

| Model | Before the agent moves | After the agent's first steps |
|---|---|---|
| Chance (guessing among open turnstiles) | 0.828 | 0.828 |
| Baseline (= RCA at this moment) | 0.747 | 0.747 |
| KPCA (kinematic prediction) | 0.390 | 0.268 |
| **MPCA (mentalistic prediction: goal inference)** | **0.231** | **0.196** |
| Mentalistic+ (MPCA + attentiveness) | 0.232 | 0.195 |

- MPCA beat KPCA for **11 of 11** participants at both decision times, almost entirely on trials where
  the agent's own turnstile was closed, so that its destination had to be inferred from the
  configuration of open and closed turnstiles.
- Adding the agent's attentiveness (Mentalistic+) did not improve predictions: better than MPCA for
  6 of 11 participants before the agent moves and 8 of 11 after its first steps.

**The agent's attentiveness had only weak effects.** On 500 key trials where the agent's own turnstile
was open (so it walked the same straight path in both conditions), compared within matched
configurations for each participant (Bayesian paired t-tests, JZS prior r = 0.707):

| Measure (inattentive vs attentive agent) | Difference | Participants | BF10 |
|---|---|---|---|
| Walking speed before the agent's switch point | 0.873 vs 0.849 m/s | 9 of 11 faster | 2.7 (weak) |
| Frames spent looking at the agent | 4.9% vs 6.3% | 8 of 11 less | 2.0 (weak) |
| Turnstile chosen, relative to the agent's lane | — | — | 0.90 (inconclusive) |

BF10 above 1 favors an effect of attentiveness and below 1 favors none; 1–3 is weak evidence.

---

## The study in brief

- **Space.** Four turnstiles, T0–T3 from left to right, 1.25 m apart, 5.5 m from the start line
  (lane centers at x = −1.655, −0.405, 0.845, 2.095 m). "Gate" and "turnstile" mean the same thing in
  the code.
- **Start.** The participant and the agent start in adjacent lanes, in front of T1 and T2; the agent
  starts 1 m ahead. `SubjectLeft = True` ("SA") means the participant is at T1 and the agent at T2;
  `False` ("AS") the reverse.
- **Configuration.** Which turnstiles are open, written as four characters, O = open and X = closed
  (e.g. `XOOX` = T1 and T2 open). All 15 configurations with at least one open turnstile occur.
- **The agent.** Walks at 1.2 m/s once the participant steps forward. An attentive agent whose own
  turnstile is closed heads straight for the nearest open one. An inattentive agent whose own turnstile
  is closed first walks toward it, then switches to the nearest open one about 3 m in (a "feint"), as
  someone who hadn't noticed the closure might. When two open turnstiles are equally near, the
  destination is fixed per trial type in the trial definitions.
- **Task.** Reach the exit within 10 s of the agent appearing. Failed attempts (timeout, illegal
  crossing, collision) are rerun later in the session.
- **Session.** 88 trials: 80 regular trials (10 two- and three-open configurations × attentiveness ×
  start side × 2), the 4 one-open configurations and 2 all-open (OOOO) trials with an attentive agent,
  and 2 extra inattentive OOOO trials (the earliest participants ran an 86-trial version without
  those 2). The trial definitions are in
  `config/ToMSession_4gate_v3_CORRECTED.asset`.

---

## The models

Each model scores every open turnstile $i$ with a utility and turns the utilities into choice
probabilities with a softmax over the open turnstiles:

$$
U_i = -d_i - \lambda\, a_i, \qquad
P(\text{choose } i) = \frac{\exp(\beta\, U_i)}{\sum_{j \,\in\, \text{open}} \exp(\beta\, U_j)}
$$

where $d_i$ is the distance from the participant's start to turnstile $i$, $a_i$ is how much the model
expects the agent to use turnstile $i$ (0 to 1), $\lambda$ is how strongly the participant avoids it,
and $\beta$ sets how deterministic choices are. Parameters are fit by maximum likelihood (L-BFGS-B;
$\beta \in [0, 200]$, $\lambda \in [-5, 5]$ m). Models differ only in $a_i$:

| Model | Code name | What it expects the agent to use |
|---|---|---|
| Baseline | `Baseline` | nothing (ignores the agent) |
| RCA (reactive collision avoidance) | — | same as Baseline at the decision moment (the agent is not yet in the participant's path), so not fit separately |
| KPCA (kinematic prediction) | `KPCA` | the turnstile in the agent's own lane, from its position and motion |
| MPCA (mentalistic prediction) | `MPCA` | the turnstile the agent *must* use given the configuration: its own if open, else the nearest open one (split 50/50 at ties) |
| Mentalistic+ (MPCA+) | `MPCAPlus` | as MPCA, with separate λ for an attentive and an inattentive agent |
| SideCheck (control) | `SideCheck` | as KPCA, with separate λ by attentiveness |

Models are compared at two decision times: **before the agent moves** (about 1.2 s into the trial, when
participants typically start committing to a turnstile) and **after the agent's first steps** (an
attentive agent's beeline then reveals its destination to every model that uses motion).

*Naming note.* The code names match the paper's names since Dec 17, 2026. Earlier result files called
MPCA "Teleological" and Mentalistic+ "MPCA".

---

## Repository layout

| Path | What | In git? |
|---|---|---|
| `code/TOM_trial_csv_generator.ipynb` | raw frames + scene events → one row per trial attempt, and trajectory animations | yes |
| `code/frame_metrics.py` | extra per-trial metrics from the raw frames (whole-trial speed, geometric gaze) | yes |
| `code/TOM_data_analysis_modeling.ipynb` | pools participants, applies exclusions, builds the analysis set, figures, decision-time analysis (Section N) | yes |
| `code/ToM_bayes_main.R` | Bayes factors for the attentiveness effect | yes |
| `code/tom_choice_models.py` | the model comparison above | yes |
| `code/tom_model_recovery.py` | model-recovery check (simulate from each model, refit all) | yes |
| `code/plot_choice_models*.py` | figures for the model comparison | yes |
| `config/ToMSession_4gate_v3_CORRECTED.asset` | trial definitions (Unity asset) | yes |
| `sample_data/` | headset files for P10 and P11, trimmed to 14 trial attempts each (see below) | yes |
| `sample_output_examples/` | four trajectory animations made from the sample data | yes |
| `data/`, `figures/`, `results/` | participant data, generated figures and result tables | no (local only) |

In the modeling notebook, only Section 0 (which builds the analysis set) and Section N (decision-time
analysis) are current. Everything between them, Groups 1–5 and Sections A–M, is marked **Legacy (not
reported)**: earlier exploratory analyses kept for the record.

---

## Setup

Python (3.13 was used):

```
python3 -m venv ~/venvs/tom && source ~/venvs/tom/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name tom
```

R (4.4 was used) with the `BayesFactor` package: `install.packages("BayesFactor")`.

Every script and notebook finds the project root by itself (the nearest folder containing `code/` and
`data/`; the generator also accepts `sample_data/` in place of `data/`), so they can be run from the root
or from `code/`.

---

## Running the pipeline

1. **Raw files.** Put each participant's headset files in `data/raw/`, named
   `MMDD_PNN_EyeTracking_<session>.csv` plus the matching `_SceneEvents.csv` and tutorial files.
   Add them to `participant_file_names` and `tutorial_participant_file_names` (generator, cell 2) and
   to `FILES` in `code/frame_metrics.py`.
2. **Trial tables and animations.** In `code/TOM_trial_csv_generator.ipynb`, set `participant_num` and
   the switches `MAKE_CSV` / `MAKE_PLOTS` in cell 1, then Run All; repeat for each participant. Writes
   `data/trial_summary/df_trial_summary_P<n>.csv` and animations in `figures/plots/`.
3. **Frame metrics.** `python code/frame_metrics.py` → `data/trial_summary/df_frame_metrics.csv`.
4. **Analysis set.** Restart and Run All on `code/TOM_data_analysis_modeling.ipynb`. Section 0.5 applies
   the exclusions and Section 0.7 writes `data/trial_summary/df_analysis_set_D.csv`.
5. **Bayes factors.** `Rscript code/ToM_bayes_main.R` → `results/bf_attentiveness.csv`,
   `results/bf_interaction.csv`.
6. **Models.** `python code/tom_choice_models.py` and `python code/tom_choice_models.py after_agent_moves`
   → `results/choice_models_{summary,by_participant,params}_<decision time>.csv`.
7. **Figures (optional).** `python code/plot_choice_models.py` (and the two other plot scripts) →
   `figures/choice_models/`.

### Try it on the sample data

`sample_data/` lets you run the first stage of the pipeline (step 2 above: frames to trial tables and
trajectory animations) without the full data set. It holds the headset files of two participants:

| File | What |
|---|---|
| `P10_EyeTracking.csv`, `P11_EyeTracking.csv` | frame-by-frame log (about 90 frames per second): head and eye tracking, agent position, trial state |
| `P10_EyeTracking_SceneEvents.csv`, `P11_…` | event log: turnstile passes, agent spawns and feints, trial starts, completions and failures |
| `P10_Tutorial_EyeTracking.csv`, `P11_…` (and their `_SceneEvents.csv`) | the practice session before the main session, complete |

The main sessions are trimmed to **14 trial attempts each**, chosen so that together they cover all 15
configurations, both start sides, attentive and inattentive agents, and feint and non-feint trials.
P10's 14 include a failed attempt (run 3, OXXX-AS-Att) and its rerun later in the session (run 10). The
kept rows are unchanged; only the session ID and date in each file's header were replaced.

To run it, open `code/TOM_trial_csv_generator.ipynb` and, in cell 1:

1. Set `USE_SAMPLE_DATA = True`.
2. Set `participant_num` to **10 or 11** (the only participants in the sample; any other number stops
   with an error).
3. Set `MAKE_CSV` and/or `MAKE_PLOTS`. For a single-trial animation (`option = 1`), `run_num` is **1 to
   14**, the attempts in the order they ran. Set `tutorial = True` for the practice session instead
   (plots only: the tutorial has no agent, so set `MAKE_CSV = False`).
4. Run All.

Outputs go to `sample_output/` (not tracked by git), never to `data/` or `figures/`:
`sample_output/trial_summary/df_trial_summary_P10.csv` (one row per attempt, 14 rows) and animations in
`sample_output/plots/`, named `P{participant}_T{run}_orig{original trial}_{scenario}.gif`.
`sample_output_examples/` shows four of them, including P10's failed attempt and its rerun.

The trial tables match the corresponding rows of the full data, except that `RunOrder` counts 1 to 14,
and that the Zone A/B split point (`used_split_z`, the participant's average feint position) is
estimated from the few feint trials in the sample, so Zone A/B measures can differ slightly. The later
steps (frame metrics, analysis set, Bayes factors, models) need all participants and do not run on the
sample.

---

## Exclusions and participants

- 13 people took part in the sessions analyzed here. Two (P7, P8) are excluded because they received a
  different build in which the agent feinted regardless of attentiveness.
- Within the remaining 11, the analysis set drops failed attempts (they were rerun), one empty trial,
  trials where a build error made the agent walk at 1.0 m/s instead of 1.2 (6 per participant for
  P1–P6 and P9), and the 2 extra inattentive OOOO trials that only some participants had:
  999 recorded attempts → 903 trials.
- Exclusions are made for design or build reasons only, never because of a participant's results.

---

## Data columns (trial tables)

| Column | Meaning |
|---|---|
| `Participant`, `scenario` | participant ID; trial type, e.g. `OXOO - AS - Inatt` |
| `T_Config`, `T0_open`…`T3_open` | configuration and which turnstiles are open |
| `Attentive`, `SubjectLeft`, `Feint` | agent attentive; participant started at T1 ("SA"); agent feinted |
| `SubjectTChoice` | turnstile the participant walked through (0–3) |
| `SubjectGateOpen`, `AgentGateOpen` | whether the turnstile directly ahead of the participant / agent was open |
| `RunOrder`, `IsRepeat`, `TrialNumber` | order the attempts ran; rerun of a failed trial; Unity's trial number (see known issues) |
| `*_A`, `*_B` | metrics in Zone A (start of the trial until the agent's switch point, about 3 m) and Zone B (after it) |
| `signed_shift` | lanes moved away from (−) or toward (+) the agent's side |

---

## Known issues

- **`TrialNumber` for reruns.** Unity numbers a rerun of a failed trial after the last trial in the
  session (e.g. 89) rather than where it actually ran. Use `RunOrder` for the order trials ran.
- **`AgentTChoice`** (the turnstile the agent was programmed to use) comes from the trial-definition
  file (`config/ToMSession_4gate_v3_CORRECTED.asset`). Trial tables made before Dec 17, 2026, with an
  older copy of that file, gave the wrong turnstile on the XOXO-AS trials. None of the reported analyses
  use this column.
- **Head height (y) is not comparable across builds.** Sessions from Dec 10, 2026 onward use a
  different tracking origin; x and z are unaffected.

---

## Credits and license

**Credits:** Jakub Suchojad, Karin Stromswold, Jacob Feldman.

**License:** the code is released under the [MIT License](LICENSE.md). The sample data in
`sample_data/` and the example animations in `sample_output_examples/` are released under
[CC BY 4.0](sample_data/LICENSE.md).
