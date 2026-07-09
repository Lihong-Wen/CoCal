# -*- coding: utf-8 -*-
"""Single frame, dual y-axis. LEFT axis = record-level coherence (real ref + synthetic
climbing, shaded gap closing 0.525->0.128). RIGHT axis = prevalence error 1 - Pearson r
(steel), pinned in the low band (<=0.006 at every scale) -> code-frequency fidelity is
already near-perfect while record-level coherence still needs more data. Reads g5 json."""
import os, json
from _env import ROOT
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["axes.unicode_minus"] = False

AAAI = ROOT
OUT = os.path.join(AAAI, "figs")
GRAY, STEEL, RED = "0.45", "#4f86b8", "#d1495b"


def main():
    d = json.load(open(os.path.join(AAAI, "g5_headroom_vs_datasize.json")))
    real = float(d["score_real_test"])
    rows = sorted(d["rows"], key=lambda r: r["N"])
    N = np.array([r["N"] for r in rows], float)
    synth = np.array([r["gen_critic_score"] for r in rows])
    gap = np.array([r["headroom_real_minus_gen"] for r in rows])
    rval = np.array([r["fidelity_prev_pearson"] for r in rows])

    fig, axL = plt.subplots(figsize=(7.2, 3.7))   # flat: single-column single figure
    axL.set_xscale("log")

    # ---- LEFT axis: coherence ----
    axL.fill_between(N, synth, real, color=RED, alpha=.13, label="coherence gap")
    axL.plot(N, [real] * len(N), "--", color=GRAY, lw=1.8, label="real coherence")
    axL.text(np.sqrt(N[0] * N[-1]), real - 0.018, f"{real:.2f}", color=GRAY,
             ha="center", va="top", fontsize=11)
    axL.plot(N, synth, "-o", color=RED, lw=2.6, ms=9, markeredgecolor="white",
             markeredgewidth=1.1, label="synthetic coherence")
    for i in (0, len(N) - 1):                       # annotate only first & last gap
        axL.annotate("", xy=(N[i], real), xytext=(N[i], synth[i]),
                     arrowprops=dict(arrowstyle="<->", color=RED, lw=1.6))
        xt, ha = (N[i] * 1.13, "left") if i == 0 else (N[i] * 0.88, "right")   # last gap -> left, inside the gap region
        axL.text(xt, (real + synth[i]) / 2, f"gap\n{gap[i]:.3f}", ha=ha, va="center",
                 fontsize=11.5, color=RED, fontweight="bold")
    axL.set_ylim(0, 0.81); axL.set_yticks([0, 0.2, 0.4, 0.6, 0.8])   # crop empty 0.8-1.0
    axL.set_xlim(N[0] / 1.3, N[-1] * 1.5)
    axL.set_xticks(N); axL.set_xticklabels(["500", "2k", "8k", "40k"], fontsize=12.5)
    axL.minorticks_off(); axL.tick_params(axis="y", labelsize=11.5, colors=RED)
    axL.set_ylabel("coherence score", fontsize=13.5, color=RED)
    axL.set_xlabel("Training scale  $N$", fontsize=13.5)
    axL.spines["top"].set_visible(False); axL.spines["left"].set_color(RED)
    axL.grid(axis="y", color="0.93", lw=0.8); axL.set_axisbelow(True)

    # ---- RIGHT axis: prevalence error 1 - Pearson r (pinned to the bottom band) ----
    err = 1 - rval
    axR = axL.twinx()
    axR.set_ylim(0, 0.03)                             # 1-r ~0.006 -> low flat band, clear of coherence
    axR.plot(N, err, "-s", color=STEEL, lw=2.4, ms=8, markeredgecolor="white",
             markeredgewidth=1.0, zorder=5)
    for i in range(len(N)):
        axR.annotate(f"{err[i]:.3f}", (N[i], err[i]), textcoords="offset points", xytext=(0, -15),
                     ha="center", fontsize=11, color=STEEL, fontweight="bold")
    axR.set_yticks([0, 0.006, 0.012, 0.018, 0.024, 0.03])
    axR.tick_params(axis="y", labelsize=11, colors=STEEL)
    axR.set_ylabel("$1-$Pearson $r$", fontsize=13.5, color=STEEL)
    axR.spines["right"].set_color(STEEL); axR.spines["top"].set_visible(False)
    axR.spines["left"].set_color(RED)               # twin axis sits on top: color its left spine red too
    axL.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), fontsize=10, framealpha=.94)
    fig.tight_layout()
    p = os.path.join(OUT, "scale_overlay.png")
    fig.savefig(p, dpi=190, facecolor="white", bbox_inches="tight"); plt.close(fig)
    print("saved", p, flush=True)
    print(f"gap={[round(x,3) for x in gap]}  1-r={[round(1-x,4) for x in rval]}", flush=True)


if __name__ == "__main__":
    main()
