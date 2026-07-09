# -*- coding: utf-8 -*-
"""the paper gap x fidelity scatter, rebuilt DIRECTLY from the *_stdmetrics.json files that back
a paper table / a paper table / a paper table, so every plotted point equals a table value
(no independent recompute -> no figure/table mismatch). Pure matplotlib, no torch.
x = coherence gap (real - cohort); y = Uni-R^2 fidelity. Each model: Raw/Threshold-70%/Top-K/CoCal."""
import os, json
from _env import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

AAAI = ROOT
OUT = os.path.join(AAAI, "figs")
STEEL, AMBER, RED, GREEN = "#4f86b8", "#e8a33d", "#d1495b", "#2a9d4a"
col = {"raw": STEEL, "thr": AMBER, "topk": RED, "cocal": GREEN}

JOBS = [
    ("HALO", "halo_mimic3_records_stdmetrics.json"),
    ("PromptEHR", "promptehr_mimic3_records_stdmetrics.json"),
    ("MSIC", "msic_mimic3_records_ho_stdmetrics.json"),
]
ROW = {"raw": "Raw (rand-M)", "thr": "Threshold 70% (Coogee)",
       "topk": "Top-K critic", "cocal": "Ours dist-match"}
# label parked in empty space near each model's cluster
LPOS = {"HALO": (0.135, 0.992, "left"), "PromptEHR": (0.30, 0.955, "left"), "MSIC": (0.40, 0.815, "left")}


def load():
    out = {}
    for tag, fn in JOBS:
        d = json.load(open(os.path.join(AAAI, fn)))
        out[tag] = {nm: (float(d["rows"][ROW[nm]]["gap"]), float(d["rows"][ROW[nm]]["Uni_R2"]))
                    for nm in ROW}
    return out


def main():
    P = load()
    fig, ax = plt.subplots(figsize=(7.7, 6.1))
    ax.set_xlim(-0.205, 0.575); ax.set_ylim(0.68, 1.06)
    ax.axvspan(-0.5, 0, color=RED, alpha=.05)                 # over-typical zone
    ax.axvline(0, color="0.45", lw=1.3, ls="--", zorder=1)
    for tag, _ in JOBS:
        pt = P[tag]
        ax.annotate("", xy=pt["cocal"], xytext=pt["raw"], zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.4, alpha=.85, shrinkA=11, shrinkB=11))
        for nm, c in [("thr", AMBER), ("topk", RED)]:
            ax.annotate("", xy=pt[nm], xytext=pt["raw"], zorder=2,
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, alpha=.5,
                                        linestyle="--", shrinkA=11, shrinkB=11))
        for nm in ["raw", "thr", "topk", "cocal"]:
            ax.scatter(*pt[nm], marker="o", color=col[nm], s=200, edgecolor="0.2", lw=1.0, zorder=3)
        x, y, ha = LPOS[tag]
        ax.text(x, y, tag, fontsize=12, fontweight="bold", color="0.2", zorder=4, ha=ha)
    ax.scatter(0, 1.0, marker="*", color="0.3", s=360, edgecolor="k", lw=.7, zorder=5)
    ax.text(0.0, 1.012, "real (ideal)", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="0.3")
    ax.text(-0.135, 0.87, "over-typical", color=RED, fontsize=14, ha="center", va="center",
            fontweight="bold", rotation=90)
    ax.set_xlabel("coherence gap  $\\Delta_c$   (0 = real;  $<$0 = over-typical)", fontsize=13.5)
    ax.set_ylabel("fidelity  (Uni-$R^2$)", fontsize=13.5)
    ax.tick_params(labelsize=12); ax.spines[["top", "right"]].set_visible(False)
    h = [Line2D([0], [0], marker="o", ls="", color=col[k], mec="0.2", ms=11,
                label={"raw": "Raw", "thr": "Threshold 70%", "topk": "Top-K", "cocal": "CoCal"}[k])
         for k in ["raw", "thr", "topk", "cocal"]]
    h += [Line2D([0], [0], color=GREEN, lw=2.4, label="$\\to$CoCal: calibrate"),
          Line2D([0], [0], color="0.5", lw=1.6, ls="--", label="$\\to$Threshold/Top-K: maximize")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.004, 0.004), fontsize=10.5, framealpha=.93)
    fig.tight_layout()
    p = os.path.join(OUT, "dist_overshoot_2axis.png")
    fig.savefig(p, dpi=160); plt.close(fig)
    for tag, _ in JOBS:
        print(tag, {k: (round(v[0], 3), round(v[1], 3)) for k, v in P[tag].items()})
    print("saved ->", p)


if __name__ == "__main__":
    main()
