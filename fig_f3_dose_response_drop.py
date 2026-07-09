# -*- coding: utf-8 -*-
"""F3 (dose-response, paired-drop) for the paper clinical validity.
MAIN: per-record PAIRED drop = c_eval(clean) - c_eval(replaced), same record, for k=1,2,3
drug codes REPLACED (total drug count held fixed). Mismatch group = drugs whose indication
diagnosis is absent from the record; control = indication-matched drugs, same # of swaps.
Density violin + jittered points + mean line; a 0-baseline = "no change". The cloud sits above
0 and rises with k; the indication-matched control stays near 0.
Per-record scores: figs/_g12_per_record.npz (g12_clinical_validity.py).
Sized for single-column print (~3.3in): compact canvas + large fonts so text stays legible."""
import os
from _env import ROOT
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIGDIR = os.path.join(ROOT, "figs")
NPZ = os.path.join(FIGDIR, "_g12_per_record.npz")
RED = "#d1495b"
MAXPTS = 500


def main():
    d = np.load(NPZ)
    rng = np.random.RandomState(0)
    drops = {k: d["clean"] - d[f"contradict_{k}"] for k in (1, 2, 3)}
    cdrop = {k: d["clean"] - d[f"control_{k}"] for k in (1, 2, 3)}
    mline = [0.0] + [float(drops[k].mean()) for k in (1, 2, 3)]
    cline = [0.0] + [float(cdrop[k].mean()) for k in (1, 2, 3)]
    pct = {k: (drops[k] > 0).mean() * 100 for k in (1, 2, 3)}

    XL, XR = 0.5, 3.5
    fig, ax = plt.subplots(figsize=(6.8, 3.6))   # flat: single-column single figure
    ax.set_xlim(XL, XR)
    ax.axhline(0, color="0.5", lw=1.3, ls=(0, (5, 3)), zorder=1)
    parts = ax.violinplot([drops[k] for k in (1, 2, 3)], positions=[1, 2, 3],
                          widths=0.82, showmeans=False, showmedians=False, showextrema=False)
    for b in parts["bodies"]:
        b.set_facecolor(RED); b.set_alpha(0.16); b.set_edgecolor(RED); b.set_linewidths(0.8)
    for k in (1, 2, 3):
        a = drops[k]
        if len(a) > MAXPTS:
            a = a[rng.choice(len(a), MAXPTS, replace=False)]
        jx = k + rng.uniform(-0.33, 0.33, size=len(a))
        ax.scatter(jx, a, s=7, color=RED, alpha=0.12, edgecolors="none", zorder=2)
    # share-of-records-that-dropped, near the top (white bbox for legibility)
    bb = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85)
    for k in (1, 2, 3):
        ax.text(k, 0.40, f"{pct[k]:.0f}%", ha="center", va="center", fontsize=15,
                color=RED, fontweight="bold", bbox=bb, zorder=6)
    ax.text(XL + 0.05, 0.345, "% of records that dropped", ha="left", va="center",
            fontsize=11.5, color=RED, zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    # mean line (red) + control reference (gray) — with legend
    ax.plot([1, 2, 3], mline[1:], "-o", color=RED, lw=2.6, ms=9, zorder=5,
            markeredgecolor="white", markeredgewidth=1.1,
            label="drug-diagnosis mismatch")
    for k in (1, 2, 3):
        ax.annotate(f"+{mline[k]:.3f}", (k, mline[k]), textcoords="offset points",
                    xytext=(0, 16), ha="center", fontsize=14, color=RED, fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    ax.plot([1, 2, 3], cline[1:], "--o", color="0.55", lw=2.0, ms=6, zorder=4,
            label="indication-matched control")
    ax.legend(loc="lower left", fontsize=12.5, frameon=True, framealpha=0.9, borderpad=0.6)

    ax.set_ylim(-0.3, 0.46)
    ax.set_ylabel("coherence drop  $c_{\\mathrm{eval}}(x)\\!-\\!c_{\\mathrm{eval}}(\\tilde{x}^{(k)})$", fontsize=14)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["1", "2", "3"], fontsize=14)
    ax.tick_params(axis="y", labelsize=13)
    ax.set_xlabel("$k$  (drug codes replaced per record)", fontsize=14.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.8)
    ax.set_axisbelow(True)

    p = os.path.join(FIGDIR, "F3_dose_response_drop.png")
    fig.savefig(p, dpi=200, facecolor="white", bbox_inches="tight")
    print("saved", p, flush=True)
    print(f"mean drop={[round(x,4) for x in mline]}  pct>0={ {k:round(pct[k]) for k in (1,2,3)} }", flush=True)


if __name__ == "__main__":
    main()
