"""
G18 — step 4+5: SOFT support-aware distribution matching + ENSEMBLE selection.

Diagnostics (g17): low-resource pools lack high-coherence mass (support 0.58-0.70,
top score-bins ~empty), and critic-A/B agree only moderately (Spearman 0.4-0.6).
So: (a) hard binning can't fill empty bins -> use SOFT importance-weighting that
matches real's score distribution AS BEST the support allows; (b) ENSEMBLE the
selection critics to cut per-critic noise. Evaluate on a held-out critic-B
(disjoint from the ensemble) with KS + Wasserstein.

Compare per generator x regime: raw / hard-dist (ens) / soft-dist (ens).
Decisive: does soft+ensemble shrink the held-out gap/KS at LOW resource vs hard?
(bounded by support -> honest if it only partly helps.)
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch
from scipy.stats import ks_2samp, wasserstein_distance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, MODS, VOCAB
from guided_decode import generate as ar_generate
from eval_pipeline import train_critic, cscore, prevalence, _mh_matrix, _corrupt, pairwise_jaccard
from medgan import train_medgan, generate_medgan, _fid
from distmatch import dist_match_select

OUTDIR = ROOT


def ens_score(critics, recs, device):
    return np.mean([cscore(c, recs, MODS, VOCAB, device) for c in critics], axis=0)


def soft_match_select(pool, sEns, real_ens, real_prev, M, n_bins=20):
    """importance-weighted resample toward real's score distribution (support-aware:
    can only reweight existing records, never fill empty bins)."""
    lo = min(float(real_ens.min()), float(sEns.min()))
    hi = max(float(real_ens.max()), float(sEns.max()))
    edges = np.linspace(lo, hi, n_bins + 1)
    rh, _ = np.histogram(real_ens, edges); rh = rh / max(1, rh.sum())
    ph, _ = np.histogram(sEns, edges); ph = ph / max(1, ph.sum())
    b = np.clip(np.digitize(sEns, edges) - 1, 0, n_bins - 1)
    w = rh[b] / (ph[b] + 1e-6)
    w = w / w.sum()
    idx = np.random.choice(len(pool), size=min(M, len(pool)), replace=False, p=w)
    return [pool[i] for i in idx]


def metrics(critB, recs, realB, real_prev, device, rng):
    sB = cscore(critB, recs, MODS, VOCAB, device)
    return {"critB": round(float(sB.mean()), 4), "gap": round(float(realB.mean() - sB.mean()), 4),
            "KS": round(float(ks_2samp(sB, realB).statistic), 4),
            "Wass": round(float(wasserstein_distance(sB, realB)), 4),
            "fid": round(_fid(recs, real_prev), 4), "jac": round(pairwise_jaccard(recs, MODS, rng), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_gen", type=int, default=2000)
    ap.add_argument("--select", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device); t0 = time.time()
    print(f"device={device}", flush=True)

    pool = load_visit_codes("train", 40000, rng)
    test = load_visit_codes("test", 2000, rng)
    real_prev = prevalence(test, MODS, VOCAB)
    # ensemble (selection) = 3 critics on disjoint 8k subsets; critic-B (eval) disjoint
    ens = [train_critic(pool[i * 8000:(i + 1) * 8000], _corrupt(pool[i * 8000:(i + 1) * 8000], MODS, rng),
                        MODS, VOCAB, device, seed=10 + i) for i in range(3)]
    critB = train_critic(pool[24000:32000], _corrupt(pool[24000:32000], MODS, rng), MODS, VOCAB, device, seed=99)
    real_ens = ens_score(ens, test, device)
    realB = cscore(critB, test, MODS, VOCAB, device)
    print(f"ensemble(real)={real_ens.mean():.3f} critB(real)={realB.mean():.3f}  [{time.time()-t0:.0f}s]", flush=True)

    def ar_pool(ck):
        c = torch.load(os.path.join(OUTDIR, ck), map_location=device)
        m = GPT(**c["cfg"]).to(device); m.load_state_dict(c["model"]); m.eval()
        return ar_generate(m, None, args.n_gen, device, gamma=0.0, bs=64)

    pools = {}
    for tag, ck in [("AR_full(40k)", "g3_ar_ckpt.pt"), ("AR_low(2k)", "g6_ar_N2000.pt")]:
        print(f"gen {tag}...", flush=True); pools[tag] = ar_pool(ck)
    for tag, ntr in [("medGAN_full(20k)", 20000), ("medGAN_low(2k)", 2000)]:
        print(f"gen {tag}...", flush=True)
        ae, g = train_medgan(_mh_matrix(pool[:ntr], MODS, VOCAB), device, t0=t0)
        pools[tag] = generate_medgan(ae, g, args.n_gen, device)

    rows = {}
    for tag, p in pools.items():
        sEns = ens_score(ens, p, device)
        hard = dist_match_select(p, sEns, real_ens, real_prev, args.select)
        soft = soft_match_select(p, sEns, real_ens, real_prev, args.select)
        rows[tag] = {"raw": metrics(critB, p, realB, real_prev, device, rng),
                     "hard_dist(ens)": metrics(critB, hard, realB, real_prev, device, rng),
                     "soft_dist(ens)": metrics(critB, soft, realB, real_prev, device, rng)}

    res = {"ensemble_real": round(float(real_ens.mean()), 4), "critB_real": round(float(realB.mean()), 4),
           "real_jac": round(pairwise_jaccard(test, MODS, rng), 4), "rows": rows, "runtime_s": round(time.time() - t0, 1)}
    json.dump(res, open(os.path.join(OUTDIR, "g18_soft_ensemble.json"), "w"), indent=2)

    print(f"\n===== G18 SOFT+ENSEMBLE (eval=held-out critB={realB.mean():.3f}, real_jac={res['real_jac']:.3f}) =====", flush=True)
    print(f"{'generator':16} {'method':15}| {'critB':>6} {'gap':>7} {'KS':>6} {'Wass':>6} {'fid':>6} {'jac':>6}", flush=True)
    print("-" * 80, flush=True)
    for tag, conds in rows.items():
        for cond in ["raw", "hard_dist(ens)", "soft_dist(ens)"]:
            m = conds[cond]
            print(f"{tag:16} {cond:15}| {m['critB']:6.3f} {m['gap']:+7.3f} {m['KS']:6.3f} {m['Wass']:6.3f} {m['fid']:6.3f} {m['jac']:6.3f}", flush=True)
        print("-" * 80, flush=True)
    print("\ncompare hard vs soft at LOW resource: smaller gap/KS = better. bounded by support (g17).", flush=True)


if __name__ == "__main__":
    main()
