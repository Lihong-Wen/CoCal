# -*- coding: utf-8 -*-
"""Per-generator figures — TWO SEPARATE plots per generator (fidelity / coherence), f0-clean.
Self-built 6 = AR / medGAN / VAE x {full, low}. Scores cached to _percg_selfbuilt.npz so
re-styling is instant (no retrain). Outputs percg_{tag}_fidelity.png + percg_{tag}_coherence.png.
Published 3 are produced by fig_per_generator_pub.py (same layout + _percg_pub.npz cache)."""
import os, sys, random, time
from _env import ROOT
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, MODS, VOCAB
from guided_decode import generate as ar_generate
from eval_pipeline import train_critic, cscore, prevalence, _mh_matrix, _corrupt
from medgan import train_medgan, generate_medgan
from vae import train_vae, generate_vae

OUT = os.path.join(ROOT, "figs")
CKDIR = ROOT
CACHE = os.path.join(OUT, "_percg_selfbuilt.npz")
GRAY, GREEN, RED = "0.55", "#2a9d4a", "#d1495b"

JOBS = [
    ("AR_full_40k", "AR  ·  40k visits (high-resource)"),
    ("AR_low_2k", "AR  ·  2k visits (low-resource)"),
    ("medGAN_full_20k", "medGAN  ·  20k visits"),
    ("medGAN_low_2k", "medGAN  ·  2k visits"),
    ("VAE_full_20k", "VAE  ·  20k visits"),
    ("VAE_low_2k", "VAE  ·  2k visits"),
]


def fig_fidelity(tag, pretty, rprev, gprev):
    r = float(np.corrcoef(rprev, gprev)[0, 1])
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    m = float(max(rprev.max(), gprev.max())) * 1.02
    ax.plot([0, m], [0, m], color="0.6", lw=1, ls="--")
    ax.scatter(rprev, gprev, s=9, alpha=.35, color=GREEN, edgecolors="none")
    ax.set_xlim(0, m); ax.set_ylim(0, m)
    ax.set_xlabel("real code prevalence", fontsize=14)
    ax.set_ylabel("synthetic code prevalence", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.text(.05, .93, f"Pearson r = {r:.3f}", transform=ax.transAxes, fontsize=14, fontweight="bold", color=GREEN, va="top")
    ax.set_title(f"{pretty}\nCode-prevalence fidelity", fontsize=12, fontweight="bold", color=GREEN)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"percg_{tag}_fidelity.png"), dpi=150); plt.close(fig)


def fig_coherence(tag, pretty, rs, gs):
    gap = float(rs.mean() - gs.mean())
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    bins = np.linspace(0, 1, 31)
    ax.hist(rs, bins=bins, weights=np.full(len(rs), 100.0 / len(rs)), alpha=.55, color=GRAY, label=f"real (mean {rs.mean():.2f})")
    ax.hist(gs, bins=bins, weights=np.full(len(gs), 100.0 / len(gs)), alpha=.62, color=RED, label=f"synthetic (mean {gs.mean():.2f})")
    ax.axvline(float(rs.mean()), color="0.3", lw=1.6, ls="--"); ax.axvline(float(gs.mean()), color=RED, lw=1.6, ls="--")
    y = ax.get_ylim()[1] * .62
    ax.annotate("", xy=(float(rs.mean()), y), xytext=(float(gs.mean()), y), arrowprops=dict(arrowstyle="<->", color="black", lw=1.6))
    ax.text((float(rs.mean()) + float(gs.mean())) / 2, y * 1.05, f"gap {gap:.2f}", ha="center", fontsize=12, fontweight="bold")
    ax.set_xlabel("cross-modal coherence score", fontsize=14)
    ax.set_ylabel("% of records", fontsize=14); ax.set_xlim(0, 1)
    ax.tick_params(labelsize=12)
    ax.set_title(f"{pretty}\nCross-modal coherence", fontsize=12, fontweight="bold", color=RED)
    ax.legend(loc="upper right", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"percg_{tag}_coherence.png"), dpi=150); plt.close(fig)


def compute():
    rng = random.Random(42); torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time()
    pool = load_visit_codes("train", 40000, rng)
    test = load_visit_codes("test", 3000, rng)
    rprev = prevalence(test, MODS, VOCAB)
    crit = train_critic(pool[:12000], _corrupt(pool[:12000], MODS, rng), MODS, VOCAB, device, seed=1)
    rs = cscore(crit, test, MODS, VOCAB, device)
    N = 3000

    def ar_pool(ck):
        c = torch.load(os.path.join(CKDIR, ck), map_location=device)
        m = GPT(**c["cfg"]).to(device); m.load_state_dict(c["model"]); m.eval()
        return ar_generate(m, None, N, device, gamma=0.0, bs=64)

    gens = {
        "AR_full_40k": lambda: ar_pool("g3_ar_ckpt.pt"),
        "AR_low_2k": lambda: ar_pool("g6_ar_N2000.pt"),
        "medGAN_full_20k": lambda: generate_medgan(*train_medgan(_mh_matrix(pool[:20000], MODS, VOCAB), device, t0=t0), N, device),
        "medGAN_low_2k": lambda: generate_medgan(*train_medgan(_mh_matrix(pool[:2000], MODS, VOCAB), device, t0=t0), N, device),
        "VAE_full_20k": lambda: generate_vae(train_vae(_mh_matrix(pool[:20000], MODS, VOCAB), device, t0=t0), N, device),
        "VAE_low_2k": lambda: generate_vae(train_vae(_mh_matrix(pool[:2000], MODS, VOCAB), device, t0=t0), N, device),
    }
    out = {"rs": rs, "rprev": rprev}
    for tag, fn in gens.items():
        print(f"=== {tag} ===", flush=True)
        recs = fn()
        out[f"{tag}_gs"] = cscore(crit, recs, MODS, VOCAB, device)
        out[f"{tag}_gprev"] = prevalence(recs, MODS, VOCAB)
    np.savez(CACHE, **out)
    print(f"cached -> {CACHE}  [{time.time()-t0:.0f}s]", flush=True)
    return out


def main():
    if os.path.exists(CACHE):
        z = np.load(CACHE); P = {k: z[k] for k in z.files}
        print("loaded cache <-", CACHE, flush=True)
    else:
        P = compute()
    rs, rprev = P["rs"], P["rprev"]
    for tag, pretty in JOBS:
        fig_fidelity(tag, pretty, rprev, P[f"{tag}_gprev"])
        fig_coherence(tag, pretty, rs, P[f"{tag}_gs"])
        print(f"saved percg_{tag}_(fidelity,coherence).png", flush=True)
    print("DONE 12 self-built figs (6 gen x 2)", flush=True)


if __name__ == "__main__":
    main()
