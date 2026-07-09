# -*- coding: utf-8 -*-
"""the paper panel (a): the coherence critic detects modality swaps, not code counts.
Per-modality detection AUROC (real vs single-modality swap), the overall AUROC, and a
count-only baseline (≈ chance). Data: g1_results.json . No torch.
Styled to match F3_dose_response_drop.png so the three the paper subfigures form a uniform row."""
import os
from _env import ROOT
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIGDIR = os.path.join(ROOT, "figs")
STEEL, RED = "#4f86b8", "#d1495b"


def main():
    d = json.load(open(os.path.join(ROOT, "g1_results.json"), encoding="utf-8"))
    pm = d["per_modality_auroc"]
    overall = d["main_auroc_real_vs_corrupted"]
    countbl = d["count_baseline_auroc"]
    mods = ["drug", "diag", "lab", "proc"]
    vals = [pm[m] for m in mods]

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.set_xlim(-0.6, 4.7)
    ax.bar(range(4), vals, color=STEEL, alpha=0.9, width=0.64, zorder=3,
           edgecolor="white", linewidth=1.0)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=14,
                color=STEEL, fontweight="bold")
    # overall AUROC line + right-margin label
    ax.axhline(overall, color=STEEL, ls="-", lw=2.2, zorder=2)
    ax.text(3.62, overall, f"overall\n{overall:.2f}", ha="left", va="center",
            fontsize=12.5, color=STEEL, fontweight="bold")
    # count-only baseline (≈ chance) + right-margin label
    ax.axhline(countbl, color=RED, ls=(0, (5, 3)), lw=2.0, zorder=2)
    ax.text(3.62, countbl + 0.012, f"count-only\nbaseline {countbl:.2f}\n(≈ chance)",
            ha="left", va="bottom", fontsize=11, color=RED)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("AUROC  (real vs modality-swap)", fontsize=14)
    ax.set_xticks(range(4))
    ax.set_xticklabels(mods, fontsize=14)
    ax.tick_params(axis="y", labelsize=13)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.8)
    ax.set_axisbelow(True)

    p = os.path.join(FIGDIR, "F3a_modality_auroc.png")
    fig.savefig(p, dpi=200, facecolor="white", bbox_inches="tight")
    print("saved", p, "overall=%.4f count=%.4f" % (overall, countbl), flush=True)


if __name__ == "__main__":
    main()
