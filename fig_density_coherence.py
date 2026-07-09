# -*- coding: utf-8 -*-
"""Density x Coherence scatter — coverage vs collapse (a view F1/F2 don't give).
Each point = one record: x = codes-per-record (density), y = critic coherence score.
Gray background cloud = REAL (the manifold to cover). Per panel a same-budget (M) cohort:
  Raw        — has real's spread + low-coherence records real lacks
  Threshold  — Coogee-style keep-top-70%: lifts off the low tail, mild overshoot
  Top-K      — collapses to a high-coherence (over-typical) band, loses real's spread
  Ours       — covers the real cloud
medGAN-20k, single critic (g14 canonical view).
Per-point (density, coherence) arrays are cached to _density_points.npz so re-coloring /
re-styling is instant and needs no torch."""
import os, sys, random
from _env import ROOT
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(ROOT, "figs")
CACHE = os.path.join(OUT, "_density_points.npz")
# Cross-figure unified palette: Raw=steel (neutral baseline), Threshold/Coogee=amber (mild maximize,
# matches f0-7/threshold-sweep), Top-K=red (severe maximize), Ours=green. Real cloud=gray.
GRAY, STEEL, AMBER, RED, GREEN = "0.6", "#4f86b8", "#e8a33d", "#d1495b", "#2a9d4a"
M = 400


def compute_points():
    """Heavy path: train medGAN + critic, build cohorts, return per-point arrays. Cached."""
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ar_backbone import load_visit_codes, MODS, VOCAB
    from eval_pipeline import train_critic, cscore, prevalence, _mh_matrix, _corrupt
    from medgan import train_medgan, generate_medgan
    from distmatch import dist_match_select

    def density(recs):
        return np.array([sum(len(r[m]) for m in MODS) for r in recs], dtype=float)

    rng = random.Random(42); torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = load_visit_codes("train", 40000, rng)
    test = load_visit_codes("test", 2000, rng)
    prev = prevalence(test, MODS, VOCAB)
    ae, g = train_medgan(_mh_matrix(pool[:20000], MODS, VOCAB), device)
    medgan = generate_medgan(ae, g, 2000, device)
    crit = train_critic(pool[:12000], _corrupt(pool[:12000], MODS, rng), MODS, VOCAB, device, seed=1)
    sA = cscore(crit, medgan, MODS, VOCAB, device)
    order = np.argsort(-sA)

    real = test
    raw = [medgan[i] for i in rng.sample(range(len(medgan)), M)]
    thr_idx = order[:int(.70 * len(medgan))]                       # Coogee-style keep-top-70%
    thr = [medgan[i] for i in rng.sample(list(thr_idx), M)]        # subsample to budget M
    topk = [medgan[i] for i in order[:M]]
    ours = dist_match_select(medgan, sA, cscore(crit, real, MODS, VOCAB, device), prev, M)

    out = {}
    for key, recs in [("real", real), ("raw", raw), ("thr", thr), ("topk", topk), ("ours", ours)]:
        out[key + "_d"] = density(recs)
        out[key + "_c"] = cscore(crit, recs, MODS, VOCAB, device)
    np.savez(CACHE, **out)
    print("cached points ->", CACHE, flush=True)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(CACHE):
        z = np.load(CACHE); P = {k: z[k] for k in z.files}
        print("loaded cached points <-", CACHE, flush=True)
    else:
        P = compute_points()

    real_d, real_c = P["real_d"], P["real_c"]
    cohorts = [
        ("Raw",              "raw",  STEEL),
        ("Threshold-filter", "thr",  AMBER),
        ("Top-K",            "topk", RED),
        ("CoCal",            "ours", GREEN),
    ]
    notes = {
        "raw":  "real's spread, but a\nlow-coherence tail",
        "thr":  "drops the low tail\n→ mild overshoot",
        "topk": "all crowd at score≈1\n→ lost real's spread",
        "ours": "spans real's full range",
    }
    for name, key, _ in cohorts:
        print(f"{name:30s} density {P[key+'_d'].mean():5.1f}  coherence {P[key+'_c'].mean():.3f}", flush=True)
    print(f"{'REAL':30s} density {real_d.mean():5.1f}  coherence {real_c.mean():.3f}", flush=True)

    xhi = np.percentile(np.concatenate([real_d] + [P[k + "_d"] for _, k, _ in cohorts]), 99)
    fig, axes = plt.subplots(1, len(cohorts), figsize=(17.5, 5.3), sharex=True, sharey=True)
    for ax, (name, key, col) in zip(axes, cohorts):
        d, c = P[key + "_d"], P[key + "_c"]
        ax.scatter(real_d, real_c, s=14, color=GRAY, alpha=.16, edgecolors="none")   # real manifold
        ax.scatter(d, c, s=18, color=col, alpha=.5, edgecolors="none")
        ax.axhline(float(real_c.mean()), color="0.4", lw=1, ls="--")
        ax.set_title(name, fontsize=12.5, fontweight="bold", color=col)
        ax.set_xlabel("codes per record (density)", fontsize=10.5)
        ax.set_xlim(0, xhi); ax.set_ylim(-.03, 1.05)
        ax.text(.04, .04, notes[key], transform=ax.transAxes, fontsize=9.5, color=col, fontweight="bold", va="bottom")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("critic coherence score", fontsize=11)
    axes[0].scatter([], [], s=30, color=GRAY, alpha=.6, label="real (reference cloud)")
    axes[0].legend(loc="upper right", fontsize=8.5, framealpha=.9)
    fig.tight_layout()
    p = os.path.join(OUT, "f0-6_density_coherence.png")
    fig.savefig(p, dpi=150, facecolor="white"); print("saved", p, flush=True)


if __name__ == "__main__":
    main()
