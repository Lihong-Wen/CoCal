"""
G8 — guidance ladder, rungs A and B (cheap; rung C = Gibbs built separately).

  A. Unguided AR                          -> floor.
  B. AR multi-sample + whole-critic rerank -> best-of-N record-level SELECTION.
     = top-K critic filtering (generate many, keep critic-favored; same post-hoc
     filter paradigm as Coogee, NOT identical -- Coogee adds an external KG + LLM
     auditor we do not reproduce). Record-level, so
     each kept record is LM-valid (no per-step proc/lab distortion like G6); the
     only risk is population selection bias -> watch fidelity + counts.

Efficient B: generate ONE pool per N, score with critic-A, evaluate metrics on the
top-{50,25,10,5}% by critic-A score (percentile p ≈ best-of-(1/p)). Selection done
with critic-A; ALWAYS evaluated with held-out critic-B (disjoint data) + fidelity +
impossible-rate, to catch gaming/selection bias.

Reuses G6 low-resource AR checkpoints (g6_ar_N{500,2000}.pt).
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, prevalence, MODS, VOCAB
from guided_decode import generate, build_impossible_pairs, impossible_rate
from discriminator_control import train_disc, score, make_corrupted

OUTDIR = ROOT
CKPTS = {500: "g6_ar_N500.pt", 2000: "g6_ar_N2000.pt"}
PERCENTILES = [1.0, 0.5, 0.25, 0.1, 0.05]     # 1.0 = A (unguided); <1 = B (selection)


def fidelity(recs, real_prev):
    gp = prevalence(recs)
    keep = (real_prev > 0) | (gp > 0)
    return float(np.corrcoef(real_prev[keep], gp[keep])[0, 1])


def avg_counts(recs):
    return {m: round(float(np.mean([len(r[m]) for r in recs])), 2) for m in MODS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pool", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--critic_train", type=int, default=10000)
    ap.add_argument("--critic_epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    print(f"device={device}", flush=True)

    pool_real = load_visit_codes("train", 40000, rng)
    real_test = load_visit_codes("test", 3000, rng)
    real_prev = prevalence(real_test)
    K = args.critic_train
    A_real, B_real = pool_real[:K], pool_real[K:2 * K]
    critA = train_disc(A_real, make_corrupted(A_real, rng), device, args.critic_epochs, 256, seed=1, tag="critA", t0=t0)
    critB = train_disc(B_real, make_corrupted(B_real, rng), device, args.critic_epochs, 256, seed=2, tag="critB", t0=t0)
    pairs = build_impossible_pairs(pool_real, n_pairs=50)
    realB = float(score(critB, real_test, device).mean())
    print(f"critics done. critB(real_test)={realB:.4f}  [{time.time()-t0:.0f}s]", flush=True)

    results = {}
    for N, ck in CKPTS.items():
        c = torch.load(os.path.join(OUTDIR, ck), map_location=device)
        gpt = GPT(**c["cfg"]).to(device); gpt.load_state_dict(c["model"]); gpt.eval()
        gen = generate(gpt, None, args.pool, device, gamma=0.0, bs=args.bs)
        sA = score(critA, gen, device)
        order = np.argsort(-sA)
        rows = []
        for p in PERCENTILES:
            k = max(50, int(len(gen) * p))
            sel = [gen[i] for i in order[:k]]
            rows.append({
                "select_top": p, "n": k,
                "criticB_heldout": round(float(score(critB, sel, device).mean()), 4),
                "criticA_select": round(float(sA[order[:k]].mean()), 4),
                "fidelity": round(fidelity(sel, real_prev), 4),
                "impossible_rate": round(impossible_rate(sel, pairs), 4),
                "avg_counts": avg_counts(sel),
            })
            r = rows[-1]
            tag = "A(unguided)" if p == 1.0 else f"B(top{int(p*100)}%)"
            print(f"  N={N} {tag}: critB={r['criticB_heldout']} critA={r['criticA_select']} "
                  f"fid={r['fidelity']} imp={r['impossible_rate']}  [{time.time()-t0:.0f}s]", flush=True)
        results[f"N={N}"] = rows

    res = {"critB_real_test": round(realB, 4), "results": results,
           "pool": args.pool, "runtime_s": round(time.time() - t0, 1)}
    print("\n===== G8 LADDER A+B =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g8_ladder_AB.json"), "w"), indent=2)

    print("\n--- read (does record-level SELECTION raise held-out critic-B w/o fidelity loss?) ---", flush=True)
    for N, rows in results.items():
        a = rows[0]
        best = max(rows[1:], key=lambda r: r["criticB_heldout"])
        dB = best["criticB_heldout"] - a["criticB_heldout"]
        closed = dB / max(1e-9, realB - a["criticB_heldout"])
        print(f"{N}: A critB={a['criticB_heldout']} (fid {a['fidelity']}) -> best B top{int(best['select_top']*100)}% "
              f"critB={best['criticB_heldout']} (fid {best['fidelity']}); dB=+{dB:.3f}, closes {closed*100:.0f}% of gap", flush=True)


if __name__ == "__main__":
    main()
