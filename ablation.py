"""
G21-rigorous — component ablation under the FULLY non-circular protocol.

Closes the two leaks in the quick g21 / in g16:
  (1) one critic both selected AND evaluated  -> critic-A ENSEMBLE selects,
      independent critic-B (disjoint data + seed) evaluates.
  (2) calibration target leaked from the eval set -> a separate CALIBRATION real
      split provides G14's target score-distribution + G11's target prevalence;
      evaluation is on a DISJOINT real TEST split. Matching the calibration sample
      is now an honest generalization test (overfit -> shows up on test).

Pipeline:
  Real train  -> medGAN(20k) ; critic-A ensemble[20k:30k] ; critic-B[30k:40k]
  Real calib  -> realA target score-dist (ensemble) + target prevalence
  Synth pool  -> critic-A ensemble scores -> 5 selections (the 2x2 + Raw floor)
  Real test + critic-B -> mean gap, KS, Wasserstein (score dist)
                        + fidelity (Uni/Bi R2), Prev-L1, Jaccard

2x2 = {objective: maximize-coherence | match-score-dist} x {marginal: off | on}:
  (max,off)=top-K  (max,on)=G11  (match,off)=score-match+randfill  (match,on)=G14 full
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch
from scipy.stats import ks_2samp, wasserstein_distance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import load_visit_codes, MODS, VOCAB
from eval_pipeline import train_critic, cscore, prevalence, _mh_matrix, _corrupt, pairwise_jaccard
from constrained_selection import constrained_select
from medgan import train_medgan, generate_medgan
from distmatch import dist_match_select

OUT = os.path.join(ROOT, "g21_ablation_rigorous.json")
KEYS = ["Raw_randomM", "topK_maxOFF", "G11_maxON", "matchOFF_randfill", "G14_matchON"]


def ens(crits, recs, device):
    """critic-A ensemble score = mean over members."""
    return np.mean([cscore(c, recs, MODS, VOCAB, device) for c in crits], axis=0)


def dist_match_randfill(pool, sA, calib_scores, M, rng, n_bins=10):
    """OUTER only: G14's quantile-quota (from calibration), RANDOM in-bin fill (no marginal)."""
    N = len(pool)
    edges = np.quantile(calib_scores, np.linspace(0, 1, n_bins + 1)).astype(float)
    edges[0], edges[-1] = -1e9, 1e9
    pbin = np.clip(np.digitize(sA, edges) - 1, 0, n_bins - 1)
    quota = np.full(n_bins, M // n_bins); quota[: M - int(quota.sum())] += 1
    chosen = []
    for b in range(n_bins):
        idx = [i for i in range(N) if pbin[i] == b]; rng.shuffle(idx)
        chosen.extend(idx[:quota[b]])
    if len(chosen) < M:
        s = set(chosen); rest = [i for i in range(N) if i not in s]; rng.shuffle(rest)
        chosen.extend(rest[:M - len(chosen)])
    return [pool[i] for i in chosen[:M]]


def uni_r2(real_prev, recs):
    p = prevalence(recs, MODS, VOCAB)
    return 0.0 if np.std(p) < 1e-9 else float(np.corrcoef(real_prev, p)[0, 1] ** 2)


def bi_r2(Xreal, recs, topn=200):
    Xc = _mh_matrix(recs, MODS, VOCAB).numpy()
    top = np.argsort(Xreal.mean(0))[::-1][:topn]
    Cr = (Xreal[:, top].T @ Xreal[:, top]) / len(Xreal)
    Cc = (Xc[:, top].T @ Xc[:, top]) / len(Xc)
    iu = np.triu_indices(topn, k=1); a, b = Cr[iu], Cc[iu]
    return 0.0 if a.std() < 1e-9 or b.std() < 1e-9 else float(np.corrcoef(a, b)[0, 1] ** 2)


def metrics(critB, recs, realB_test, prev_test, Xreal_test, device, rng):
    """ALL eval via held-out critic-B + TEST references (disjoint from calibration)."""
    sB = cscore(critB, recs, MODS, VOCAB, device)
    return {"critB_mean": round(float(sB.mean()), 4),
            "gap": round(float(realB_test.mean() - sB.mean()), 4),
            "KS": round(float(ks_2samp(sB, realB_test).statistic), 4),
            "Wass": round(float(wasserstein_distance(sB, realB_test)), 4),
            "fid_uni": round(uni_r2(prev_test, recs), 4),
            "fid_bi": round(bi_r2(Xreal_test, recs), 4),
            "prev_l1": round(float(np.abs(prevalence(recs, MODS, VOCAB) - prev_test).sum()), 3),
            "jac": round(pairwise_jaccard(recs, MODS, rng), 4)}


def run_seed(seed, args, t0):
    rng = random.Random(seed)
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device(args.device)
    pool = load_visit_codes("train", 40000, rng)
    real = load_visit_codes("test", args.real, rng)
    h = len(real) // 2
    calib, test = real[:h], real[h:]                       # DISJOINT calibration vs test

    # --- critics: A ensemble (select) on [20k:30k] ; B (eval) on [30k:40k], disjoint ---
    realX = _mh_matrix(pool[:20000], MODS, VOCAB)
    ae, g = train_medgan(realX, device, t0=t0)
    medgan = generate_medgan(ae, g, args.n_gen, device)
    Aslice = pool[20000:30000]
    critA = [train_critic(Aslice, _corrupt(Aslice, MODS, rng), MODS, VOCAB, device, seed=s) for s in (11, 12, 13)]
    Bslice = pool[30000:40000]
    critB = train_critic(Bslice, _corrupt(Bslice, MODS, rng), MODS, VOCAB, device, seed=99)

    # --- calibration targets (NEVER from test) ---
    realA_cal = ens(critA, calib, device)                  # G14 target score-dist
    prev_cal = prevalence(calib, MODS, VOCAB)              # G11 / G14 target prevalence
    sA = ens(critA, medgan, device)                        # pool scored by A-ensemble

    # --- eval references (test, critic-B) ---
    realB_test = cscore(critB, test, MODS, VOCAB, device)
    prev_test = prevalence(test, MODS, VOCAB)
    Xreal_test = _mh_matrix(test, MODS, VOCAB).numpy()
    M, N = args.select, len(medgan)
    raw_idx = rng.sample(range(N), M)

    variants = {
        "Raw_randomM":       [medgan[i] for i in raw_idx],
        "topK_maxOFF":       [medgan[i] for i in np.argsort(-sA)[:M]],
        "G11_maxON":         constrained_select(medgan, sA, prev_cal, M, 3.0),
        "matchOFF_randfill": dist_match_randfill(medgan, sA, realA_cal, M, rng),
        "G14_matchON":       dist_match_select(medgan, sA, realA_cal, prev_cal, M),
    }
    out = {"critA_cal": round(float(realA_cal.mean()), 4),
           "critB_test": round(float(realB_test.mean()), 4),
           "real_jac_test": round(pairwise_jaccard(test, MODS, rng), 4)}
    for k, recs in variants.items():
        out[k] = metrics(critB, recs, realB_test, prev_test, Xreal_test, device, rng)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_gen", type=int, default=2000)
    ap.add_argument("--select", type=int, default=400)
    ap.add_argument("--real", type=int, default=4000)          # split half calib / half test
    ap.add_argument("--seeds", default="42,7,123")
    args = ap.parse_args()
    t0 = time.time()
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"device={args.device} seeds={seeds}", flush=True)

    per_seed = {}
    for sd in seeds:
        per_seed[sd] = run_seed(sd, args, t0)
        r = per_seed[sd]
        print(f"\n--- seed {sd}  critA(cal)={r['critA_cal']} critB(test)={r['critB_test']} "
              f"real_jac={r['real_jac_test']}  [{time.time()-t0:.0f}s] ---", flush=True)
        for k in KEYS:
            m = r[k]
            print(f"  {k:18s} critB={m['critB_mean']:.3f} gap={m['gap']:+.3f} KS={m['KS']:.3f} "
                  f"Wass={m['Wass']:.4f} fidU={m['fid_uni']:.3f} fidB={m['fid_bi']:.3f} "
                  f"prevL1={m['prev_l1']:.2f} jac={m['jac']:.3f}", flush=True)

    fields = ["critB_mean", "gap", "KS", "Wass", "fid_uni", "fid_bi", "prev_l1", "jac"]
    avg = {"critA_cal": round(float(np.mean([per_seed[s]["critA_cal"] for s in seeds])), 4),
           "critB_test": round(float(np.mean([per_seed[s]["critB_test"] for s in seeds])), 4),
           "real_jac_test": round(float(np.mean([per_seed[s]["real_jac_test"] for s in seeds])), 4)}
    for k in KEYS:
        avg[k] = {f: round(float(np.mean([per_seed[s][k][f] for s in seeds])), 4) for f in fields}

    res = {"protocol": "critA-ensemble select / critic-B eval / calibration!=test",
           "seeds": seeds, "select": args.select, "n_gen": args.n_gen,
           "per_seed": per_seed, "mean": avg, "runtime_s": round(time.time() - t0, 1)}
    json.dump(res, open(OUT, "w"), indent=2)

    print("\n===== G21 RIGOROUS ABLATION (mean over seeds, medGAN-20k) =====", flush=True)
    print(f"critA(cal)={avg['critA_cal']}  critB(test)={avg['critB_test']}  real_jac={avg['real_jac_test']}", flush=True)
    print(f"{'variant':18s} {'critB':>6s} {'gap':>7s} {'KS':>6s} {'Wass':>7s} {'fidU':>6s} {'fidB':>6s} {'prevL1':>7s} {'jac':>6s}", flush=True)
    for k in KEYS:
        m = avg[k]
        print(f"{k:18s} {m['critB_mean']:6.3f} {m['gap']:+7.3f} {m['KS']:6.3f} {m['Wass']:7.4f} "
              f"{m['fid_uni']:6.3f} {m['fid_bi']:6.3f} {m['prev_l1']:7.2f} {m['jac']:6.3f}", flush=True)

    g14, mof = avg["G14_matchON"], avg["matchOFF_randfill"]
    g11, tk = avg["G11_maxON"], avg["topK_maxOFF"]
    print("\n--- attribution (on held-out critic-B, test!=calibration) ---", flush=True)
    print(f"OUTER (kills overshoot, KS/Wass down): topK gap{tk['gap']:+.3f}/KS{tk['KS']:.3f} -> matchOFF gap{mof['gap']:+.3f}/KS{mof['KS']:.3f} ; "
          f"G11 gap{g11['gap']:+.3f}/KS{g11['KS']:.3f} -> G14 gap{g14['gap']:+.3f}/KS{g14['KS']:.3f}", flush=True)
    print(f"INNER (@ match, fidelity/marginal/diversity): matchOFF fidU{mof['fid_uni']:.3f}/fidB{mof['fid_bi']:.3f}/prevL1{mof['prev_l1']:.2f}/jac{mof['jac']:.3f} "
          f"-> G14 fidU{g14['fid_uni']:.3f}/fidB{g14['fid_bi']:.3f}/prevL1{g14['prev_l1']:.2f}/jac{g14['jac']:.3f}", flush=True)


if __name__ == "__main__":
    main()
