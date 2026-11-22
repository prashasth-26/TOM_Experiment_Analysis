# TOM_Experiment_Analysis

Analysis code for the RuCCS VR turnstile Theory-of-Mind experiment (VIVE Focus Vision, Unity).
Participants walk through one of four turnstile gates while a virtual agent is attentive (head up)
or inattentive (on a phone). See `PROJECT_SUMMARY.md` for the design, the state of the analysis,
known problems and next steps.

## Layout
| Folder | Contents | In git? |
|---|---|---|
| `code/` | `TOM_trial_csv_generator.ipynb` (raw frames -> trial CSVs), `TOM_data_analysis_modeling.ipynb` (pooling, statistics, figures, models), `ToM_Analysis.R` | yes |
| `config/` | `ToMSession_4gate_v2_copy.asset` (trial definitions) | yes |
| `data/raw/` | raw EyeTracking and SceneEvents CSVs per participant (100+ MB each) | no |
| `data/trial_summary/` | `df_trial_summary_P*.csv` (one row per attempt, in the order they ran) and the pooled file | no |
| `data/excluded_P7_P8/` | P7 and P8 (all-feint build): `raw/`, `trial_summary/` | no |
| `data/pilot/` | pilot and self-run data (`0612_P00`, `Self-Runs`) | no |
| `figures/plots/` | trajectory plots, named `P10_T042_orig006_OXXX-AS-Att.gif` (participant, run order, original trial, scenario) | no |
| `figures/excluded_P7_P8/plots/` | P7 and P8 trajectory plots | no |

The notebooks find the project root on their own (the nearest folder containing `code/` and
`data/`), so they run from `code/` or from the root. The generator reads and writes P7/P8 files in
the `excluded_P7_P8` folders automatically. Set `MAKE_CSV` / `MAKE_PLOTS` at the top of the generator
and use "Run all"; it makes only what is switched on. `ToM_Analysis.R` uses an absolute path.

## Setup
```
python3 -m venv ~/venvs/tom && source ~/venvs/tom/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name tom
```
Analyzed participants: P1-P6, P9-P11. P7 and P8 are excluded (they received the all-feint build).
