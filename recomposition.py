"""
G10 — Marginal-Preserving Cohort Recomposition (the user's idea; unifies the
marginal-preserving-refinement direction).

Don't GENERATE codes (that distorts marginals -> C failed). Instead REASSIGN
existing content across the cohort: hold each patient's diagnoses fixed (anchor),
and SWAP whole drug/proc/lab SETS between patients, guided by the coherence critic
toward better mutual cross-modal fit.

Because swaps are a PERMUTATION of existing modality-sets:
  - the cohort's code multiset is conserved EXACTLY -> population per-code
    prevalence is invariant -> fidelity == draft's fidelity (~0.99), ZERO tradeoff.
  - both gaming channels that sank C (modality-mix AND code-identity) physically
    vanish -- nothing is generated, only reassigned.
  - keeps ALL records (vs B selection's 10x waste + selection bias), and actively
    rematches each toward coherence (higher ceiling than B).

Algorithm: greedy swaps. Each round, random-pair the cohort; accept a pair's
modality-m set-swap iff it raises the summed critic score. Permutation => exact
marginal preservation; accept-if-improves => coherence monotonically up.

Compares A (unguided draft) vs B (top-K critic filtering) vs Recomp, on held-out
critic-B + fidelity + impossible-rate.
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, prevalence, MODS, VOCAB
from guided_decode import generate, build_impossible_pairs, impossible_rate
from discriminator_control import train_disc, score, make_corrupted
from ladder_ab import fidelity, avg_counts

OUTDIR = ROOT
CKPTS = {500: "g6_ar_N500.pt", 2000: "g6_ar_N2000.pt"}
GUIDE = ["drug", "proc", "lab"]


def recompose(records, criticA, device, rounds, rng):
    """Greedy critic-guided set swaps. diag fixed; permute drug/proc/lab sets."""
    recs = [{m: list(r[m]) for m in MODS} for r in records]
    N = len(recs)
    trace = []
    for m in GUIDE:
        for _round in range(rounds):
            idx = list(range(N)); rng.shuffle(idx)
            pairs = [(idx[2 * k], idx[2 * k + 1]) for k in range(N // 2)]
            cur = score(criticA, recs, device)                      # [N]
            prop = []
            for (i, j) in pairs:
                prop.append({mm: (recs[j][m] if mm == m else recs[i][mm]) for mm in MODS})
                prop.append({mm: (recs[i][m] if mm == m else recs[j][mm]) for mm in MODS})
            ps = score(criticA, prop, device)                       # [2*npairs]
            acc = 0
            for k, (i, j) in enumerate(pairs):
                if ps[2 * k] + ps[2 * k + 1] > cur[i] + cur[j] + 1e-6:
                    recs[i][m], recs[j][m] = recs[j][m], recs[i][m]
                    acc += 1
            trace.append((m, _round, acc))
    return recs, trace


def metrics(recs, critB, real_prev, pairs, device):
    return {"criticB_heldout": round(float(score(critB, recs, device).mean()), 4),
            "fidelity": round(fidelity(recs, real_prev), 4),
            "impossible_rate": round(impossible_rate(recs, pairs), 4),
            "avg_counts": avg_counts(recs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cohort", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=40)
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
    critA = train_disc(pool_real[:K], make_corrupted(pool_real[:K], rng), device, args.critic_epochs, 256, seed=1, tag="critA", t0=t0)
    critB = train_disc(pool_real[K:2 * K], make_corrupted(pool_real[K:2 * K], rng), device, args.critic_epochs, 256, seed=2, tag="critB", t0=t0)
    pairs = build_impossible_pairs(pool_real, n_pairs=50)
    realB = float(score(critB, real_test, device).mean())
    print(f"critics done. critB(real_test)={realB:.4f}  [{time.time()-t0:.0f}s]", flush=True)

    results = {}
    for N, ck in CKPTS.items():
        c = torch.load(os.path.join(OUTDIR, ck), map_location=device)
        gpt = GPT(**c["cfg"]).to(device); gpt.load_state_dict(c["model"]); gpt.eval()
        draft = generate(gpt, None, args.cohort, device, gamma=0.0, bs=256)
        A = metrics(draft, critB, real_prev, pairs, device)
        # B: select top-10% of a 10x pool (top-K critic filtering), so it yields ~cohort/?? — use same draft pool top10%
        sA = score(critA, draft, device)
        top = list(np.argsort(-sA)[:max(50, len(draft) // 10)])
        B = metrics([draft[i] for i in top], critB, real_prev, pairs, device)
        # Recomp
        recomp, trace = recompose(draft, critA, device, args.rounds, rng)
        R = metrics(recomp, critB, real_prev, pairs, device)
        results[f"N={N}"] = {"A_unguided": A, "B_select_top10pct": B, "Recomp": R,
                             "accepts_first_last": [trace[0], trace[len(trace) // 2], trace[-1]]}
        print(f"  N={N}: A={A['criticB_heldout']}(fid{A['fidelity']}) "
              f"B={B['criticB_heldout']}(fid{B['fidelity']}) "
              f"Recomp={R['criticB_heldout']}(fid{R['fidelity']})  [{time.time()-t0:.0f}s]", flush=True)

    res = {"critB_real_test": round(realB, 4), "rounds": args.rounds, "cohort": args.cohort,
           "results": results, "runtime_s": round(time.time() - t0, 1)}
    print("\n===== G10 MARGINAL-PRESERVING RECOMPOSITION =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g10_recomposition.json"), "w"), indent=2)

    print("\n--- read (does Recomp beat B on held-out critic-B, with fidelity intact?) ---", flush=True)
    for N, r in results.items():
        A, B, R = r["A_unguided"], r["B_select_top10pct"], r["Recomp"]
        beats = R["criticB_heldout"] > B["criticB_heldout"] and R["fidelity"] >= 0.97
        print(f"{N}: A={A['criticB_heldout']}(fid{A['fidelity']}) B={B['criticB_heldout']}(fid{B['fidelity']}) "
              f"Recomp={R['criticB_heldout']}(fid{R['fidelity']}) -> Recomp {'BEATS B (clean)' if beats else 'does not cleanly beat B'}", flush=True)


if __name__ == "__main__":
    main()
