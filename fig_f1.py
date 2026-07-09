# -*- coding: utf-8 -*-
"""F1 teaser — same synthetic data, two verdicts: fidelity says perfect, coherence says broken.
Left  = code-prevalence scatter (synth vs real) -> points hug the diagonal, R^2 ~0.99 (LOOKS perfect).
Right = cross-modal coherence-score histograms (real vs synth) -> synth shifted left = the gap (BROKEN).
Real numbers, AR generator trained on 2k patients (high fidelity, large coherence gap)."""
import os, sys, random
from _env import ROOT
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, MODS, VOCAB
from guided_decode import generate as ar_generate
from eval_pipeline import train_critic, cscore, prevalence, _corrupt

OUT = os.path.join(ROOT, "figs")
CKPT = os.path.join(ROOT, "g6_ar_N2000.pt")   # AR low-resource: fid~.99, big gap
GREEN, RED = "#2a9d4a", "#d1495b"


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(42); torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = load_visit_codes("train", 40000, rng)
    test = load_visit_codes("test", 3000, rng)
    real_prev = prevalence(test, MODS, VOCAB)

    K = 12000
    crit = train_critic(pool[:K], _corrupt(pool[:K], MODS, rng), MODS, VOCAB, device, seed=1)
    c = torch.load(CKPT, map_location=device)
    gpt = GPT(**c["cfg"]).to(device); gpt.load_state_dict(c["model"]); gpt.eval()
    synth = ar_generate(gpt, None, 3000, device, gamma=0.0, bs=256)
    syn_prev = prevalence(synth, MODS, VOCAB)

    rs = cscore(crit, test, MODS, VOCAB, device)
    ss = cscore(crit, synth, MODS, VOCAB, device)
    r = float(np.corrcoef(real_prev, syn_prev)[0, 1])
    gap = float(rs.mean() - ss.mean())
    print(f"Pearson r={r:.3f}  real_mean={rs.mean():.3f} synth_mean={ss.mean():.3f} gap={gap:.3f}", flush=True)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.6))

    # ---- LEFT: statistical fidelity (looks perfect) ----
    m = float(max(real_prev.max(), syn_prev.max())) * 1.02
    axL.plot([0, m], [0, m], color="0.6", lw=1, ls="--", zorder=1)
    axL.scatter(real_prev, syn_prev, s=9, alpha=.35, color=GREEN, edgecolors="none", zorder=2)
    axL.set_xlim(0, m); axL.set_ylim(0, m)
    axL.set_xlabel("real code prevalence"); axL.set_ylabel("synthetic code prevalence")
    axL.set_title("Code-prevalence fidelity", fontsize=13, fontweight="bold", color=GREEN)
    axL.text(.05, .93, f"Pearson r = {r:.3f}  ✓", transform=axL.transAxes,
             fontsize=15, fontweight="bold", color=GREEN, va="top")
    axL.text(.05, .83, "near-perfect prevalence\nagreement", transform=axL.transAxes,
             fontsize=10, color="0.35", va="top")

    # ---- RIGHT: cross-modal coherence (broken); y-axis = % of records ----
    bins = np.linspace(0, 1, 31)
    wr = np.full(len(rs), 100.0 / len(rs)); wsy = np.full(len(ss), 100.0 / len(ss))
    axR.hist(rs, bins=bins, weights=wr, alpha=.55, color="0.55", label=f"real  (mean {rs.mean():.2f})")
    axR.hist(ss, bins=bins, weights=wsy, alpha=.62, color=RED, label=f"synthetic  (mean {ss.mean():.2f})")
    top = axR.get_ylim()[1]; axR.set_ylim(0, top * 1.24); axR.set_xlim(0, 1)
    # darker 0.2 dividers + per-0.2-bin %: real (gray) on top, synthetic (pink) below  [f0-1 style]
    for e in (.2, .4, .6, .8):
        axR.axvline(e, color="0.6", lw=1.0, ls=":", zorder=1)
    axR.text(.012, top * 1.155, "real", ha="left", va="center", fontsize=8, fontweight="bold", color="0.35")
    axR.text(.012, top * 1.065, "synth", ha="left", va="center", fontsize=8, fontweight="bold", color=RED)
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0)]:
        pr = 100.0 * np.mean((rs >= lo) & (rs < hi if hi < 1.0 else rs <= hi))
        ps = 100.0 * np.mean((ss >= lo) & (ss < hi if hi < 1.0 else ss <= hi))
        xc = (lo + hi) / 2 + (.03 if lo == 0 else 0)   # nudge first column off the row labels
        axR.text(xc, top * 1.155, f"{pr:.0f}%", ha="center", fontsize=9.5, fontweight="bold", color="0.35")
        axR.text(xc, top * 1.065, f"{ps:.0f}%", ha="center", fontsize=9.5, fontweight="bold", color=RED)
    # mean lines + gap
    axR.axvline(rs.mean(), color="0.3", lw=1.6, ls="--")
    axR.axvline(ss.mean(), color=RED, lw=1.6, ls="--")
    y = top * 0.58
    axR.annotate("", xy=(rs.mean(), y), xytext=(ss.mean(), y),
                 arrowprops=dict(arrowstyle="<->", color="black", lw=1.6))
    axR.text((rs.mean() + ss.mean()) / 2, y * 1.06, f"gap {gap:.2f}",
             ha="center", fontsize=12, fontweight="bold")
    axR.set_xlabel("cross-modal coherence score"); axR.set_ylabel("% of records")
    axR.set_title("Cross-modal coherence", fontsize=13, fontweight="bold", color=RED)
    axR.text(.03, .66, "✗ measurably\n  less coherent", transform=axR.transAxes,
             fontsize=12, fontweight="bold", color=RED, va="top")
    axR.legend(loc="center", bbox_to_anchor=(0.60, 0.32), fontsize=9, framealpha=.92)

    fig.tight_layout()
    p = os.path.join(OUT, "F1_teaser.png")
    fig.savefig(p, dpi=150)
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
