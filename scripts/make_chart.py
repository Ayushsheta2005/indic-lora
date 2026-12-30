"""Draws docs/learning_curve.png from results/summary.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [("lora", "LoRA on Qwen3-0.6B", "#257de0"), ("e5", "e5 vectors + logistic regression", "#f47230"),
          ("tfidf", "TF-IDF + logistic regression", "#00b894")]


def main():
    s = json.loads((ROOT / "results" / "summary.json").read_text())
    tune = s["tune"]
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11})
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=200)
    for z, (kind, name, color) in enumerate(SERIES):
        pts = tune[kind]
        x, y = [p["n"] for p in pts], [100 * p["point"] for p in pts]
        ax.fill_between(x, [100 * p["lo"] for p in pts], [100 * p["hi"] for p in pts], color=color, alpha=0.12, lw=0)
        ax.plot(x, y, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=name, zorder=9 - z)
    zero = max(100 * v["point"] for k, v in tune.items() if k.startswith("zero"))
    lines = [(100 * tune["few-nearest"]["point"], "Same model, 8 nearest examples in the prompt")] if "few-nearest" in tune else []
    for y, name in [*lines, (zero, "Same model, no examples")]:
        ax.axhline(y, color=SOFT, lw=1.2, ls=(0, (4, 3)))
        ax.text(460, y + 1.2, name, color=SOFT, fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xticks([500, 2000, 8000, 21616], ["500", "2,000", "8,000", "21,616\n(all)"])
    ax.minorticks_off()
    ax.set_xlim(430, 25500)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Labelled training sentences, half Hindi and half Telugu", color=SOFT)
    ax.set_ylabel("Macro-F1 over 60 intents, %", color=SOFT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=SOFT)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.2), labelcolor=INK)
    fig.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs" / "learning_curve.png", facecolor="white")


if __name__ == "__main__":
    main()
