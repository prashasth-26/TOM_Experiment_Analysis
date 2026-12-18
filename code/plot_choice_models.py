"""
plot_choice_models.py -- bar charts of held-out mean log loss for the ladder models (Claude, Dec 1 2026)
Run:    python code/plot_choice_models.py
Input:  results/choice_models_summary_{before,after}_agent_moves.csv (from tom_choice_models.py)
Output: figures/choice_models/logloss_{before,after}_agent_moves.png, same y-axis on both.
Names:  code names match the paper: "MPCA" = goal inference, "MPCAPlus" = Mentalistic+.
        (Before Dec 17, 2026 the code called them "Teleological" and "MPCA"; older results files
        use those names.) RCA = Baseline at the decision moment.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "code").is_dir() and (p / "results").is_dir())
MODELS = [("Baseline\n= RCA", "Baseline"), ("KPCA", "KPCA"), ("MPCA", "MPCA"), ("Mentalistic+", "MPCAPlus")]
TITLES = {"before_agent_moves": "Before the agent moves", "after_agent_moves": "After the agent's first steps"}
plt.rcParams["font.size"] = 13

for t, title in TITLES.items():
    s = pd.read_csv(ROOT / "results" / f"choice_models_summary_{t}.csv").set_index("subset").loc["all trials"]
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=200)
    bars = ax.bar([m[0] for m in MODELS], [s[col] for _, col in MODELS])
    ax.bar_label(bars, fmt="%.3f")
    ax.axhline(s["chance"], linestyle="--", color="gray", label=f"Chance ({s['chance']:.3f})")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Held-out mean log loss (lower is better)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out = ROOT / "figures" / "choice_models" / f"logloss_{t}.png"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))
