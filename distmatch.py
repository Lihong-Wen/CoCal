"""
G14 — critic-score DISTRIBUTION-MATCHING selection (fixes the medGAN overshoot).

medGAN's full-data pool contains "over-typical" records the critic scores ABOVE
real (0.95-0.99 >> real 0.735). Maximizing the critic (naive/constrained top-K)
selects those -> overshoot -> negative coherence gap (nonsense "more coherent
than real"). The goal isn't to MAXIMIZE coherence; it's to MATCH real's coherence
DISTRIBUTION (real patients are a mix incl. atypical/messy ones).

Method: bin the pool by the critic-score QUANTILES of REAL; give each bin a quota
= real's mass in it; greedily fill quotas preferring records that match real's
code prevalence (marginal term). Result: selected cohort's critic-score
distribution == real's (mean ~0.735, not 0.95) AND marginals ~ real.

Test on medGAN-20k: does it pull critic_synth from 0.95 (max-select) back to ~real?
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import load_visit_codes, RANGES, MODS, VOCAB
from eval_pipeline import (train_critic, cscore, prevalence, _mh_matrix, _corrupt,
                           coverage, pairwise_jaccard)
from constrained_selection import constrained_select, code_matrix
from medgan import train_medgan, generate_medgan, _fid


def dist_match_select(pool, sA, real_scores, real_prev, M, n_bins=10):
    CM = code_matrix(pool)                                  # [N, VOCAB]
    N = len(pool)
    edges = np.quantile(real_scores, np.linspace(0, 1, n_bins + 1)).astype(float)
    edges[0], edges[-1] = -1e9, 1e9
    pbin = np.clip(np.digitize(sA, edges) - 1, 0, n_bins - 1)
    quota = np.full(n_bins, M // n_bins)
    quota[: M - int(quota.sum())] += 1                     # remainder
    cur = np.zeros(VOCAB, dtype=np.float32)
    chosen, avail = [], np.ones(N, dtype=bool)
    for _ in range(M):
        gap = real_prev - cur / max(1, len(chosen))
        cov = CM @ gap                                      # marginal-match bonus
        mask = avail & (quota[pbin] > 0)
        if not mask.any():
            mask = avail                                    # bins exhausted -> relax
        i = int(np.argmax(np.where(mask, cov, -1e30)))
        chosen.append(i); avail[i] = False; quota[pbin[i]] -= 1; cur += CM[i]
    return [pool[i] for i in chosen]


def metrics(crit, recs, real_test, real_prev, device, rng):
    sr = cscore(crit, real_test, MODS, VOCAB, device)
    ss = cscore(crit, recs, MODS, VOCAB, device)
    return {"critic_synth": round(float(ss.mean()), 4),
            "coherence_gap": round(float(sr.mean() - ss.mean()), 4),
            "fidelity": round(_fid(recs, real_prev), 4),
            "coverage": coverage(recs, MODS), "jaccard": round(pairwise_jaccard(recs, MODS, rng), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--train", type=int, default=20000)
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
    realX = _mh_matrix(pool[:args.train], MODS, VOCAB)
    ae, g = train_medgan(realX, device, t0=t0)
    medgan = generate_medgan(ae, g, args.n_gen, device)
    print(f"medGAN generated {len(medgan)}  [{time.time()-t0:.0f}s]", flush=True)

    crit = train_critic(pool[:15000], _corrupt(pool[:15000], MODS, rng), MODS, VOCAB, device, seed=1)
    real_scores = cscore(crit, test, MODS, VOCAB, device)
    sA = cscore(crit, medgan, MODS, VOCAB, device)
    realB = float(real_scores.mean())
    print(f"critic(real_test)={realB:.4f}  [{time.time()-t0:.0f}s]", flush=True)

    res = {"critic_real": round(realB, 4),
           "medGAN_raw_pool": metrics(crit, medgan, test, real_prev, device, rng),
           "max_select_constrained": metrics(crit, constrained_select(medgan, sA, real_prev, args.select, 3.0), test, real_prev, device, rng),
           "naive_topK": metrics(crit, [medgan[i] for i in np.argsort(-sA)[:args.select]], test, real_prev, device, rng),
           "DIST_MATCH": metrics(crit, dist_match_select(medgan, sA, real_scores, real_prev, args.select), test, real_prev, device, rng)}

    print("\n===== G14 DISTRIBUTION-MATCHING SELECTION (medGAN-20k) =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(ROOT, "g14_distmatch.json"), "w"), indent=2)
    dm = res["DIST_MATCH"]; mx = res["max_select_constrained"]
    print(f"\nreal critic={realB:.3f}", flush=True)
    print(f"  max-select critic_synth={mx['critic_synth']} (gap {mx['coherence_gap']}, overshoot)", flush=True)
    print(f"  DIST-MATCH critic_synth={dm['critic_synth']} (gap {dm['coherence_gap']}, fid {dm['fidelity']})", flush=True)
    ok = abs(dm["critic_synth"] - realB) < 0.05 and dm["fidelity"] >= 0.96
    print("VERDICT:", "FIXED — dist-match lands at real coherence, no overshoot, fidelity intact"
          if ok else "partial — check numbers", flush=True)


if __name__ == "__main__":
    main()
