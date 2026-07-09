# -*- coding: utf-8 -*-
"""the paper panel (b): coherence is a different axis from statistical fidelity.
Mean discriminator score on three record types — real / modality-swap / generated — for the
coherence critic c_psi vs a fidelity discriminator d_phi. Each presses down a different record
type (c_psi: swap; d_phi: generated) and the two scores barely correlate (Spearman rho=0.07).
Data: g3_discriminator_control.json . No torch.
Styled to match F3_dose_response_drop.png."""
import os
from _env import ROOT
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIGDIR = os.path.join(ROOT, "figs")
STEEL, STEEL_D, GRAY, GRAY_D = "#4f86b8", "#2c5f88", "#b3b3b3", "#7d7d7d"


def main():
    d = json.load(open(os.path.join(ROOT, "g3_discriminator_control.json"), encoding="utf-8"))
    ms = d["mean_scores"]
    rho = d["spearman_Ccoh_vs_Dfid_on_pool"]
    cats = ["real", "modality-swap", "generated"]
    keys = ["real", "corrupted", "generated"]
    ccoh = [ms["C_coh"][k] for k in keys]
    dfid = [ms["D_fid"][k] for k in keys]

    x = np.arange(3)
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    b1 = ax.bar(x - w / 2, ccoh, w, color=STEEL, zorder=3, edgecolor="white", linewidth=1.0,
                label=r"coherence critic $c_{\mathrm{eval}}$")
    b2 = ax.bar(x + w / 2, dfid, w, color=GRAY, zorder=3, edgecolor="white", linewidth=1.0,
                label=r"fidelity discriminator $d_\phi$")
    # darken the record type each discriminator presses down (its minimum)
    b1[int(np.argmin(ccoh))].set_color(STEEL_D)
    b2[int(np.argmin(dfid))].set_color(GRAY_D)
    for rects, vals in ((b1, ccoh), (b2, dfid)):
        for r, v in zip(rects, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=11.5, color="0.25")
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("mean score  ($\\uparrow$ = judged real)", fontsize=13.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=13.5)
    ax.tick_params(axis="y", labelsize=13)
    ax.legend(fontsize=11.5, loc="upper right", frameon=True, framealpha=0.92)
    ax.text(0.02, 0.99, fr"Spearman $\rho={rho:.2f}$", transform=ax.transAxes,
            ha="left", va="top", fontsize=13, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.95))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.8)
    ax.set_axisbelow(True)

    p = os.path.join(FIGDIR, "F3b_coherence_vs_fidelity.png")
    fig.savefig(p, dpi=200, facecolor="white", bbox_inches="tight")
    print("saved", p, "rho=%.4f" % rho, flush=True)


if __name__ == "__main__":
    main()
