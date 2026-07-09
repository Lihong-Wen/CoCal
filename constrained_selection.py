"""
G11 — the method (final form): coherence-maximizing, DISTRIBUTION-CONSTRAINED
selection. Fixes naive top-K selection's bias and lifts novelty above a plain
top-K critic threshold filter.

Naive B (top-K by critic) raises coherence but biases the cohort: marginals drift,
modality counts shift, diversity drops. Constrained selection instead picks a
coherent subset whose code-prevalence + modality-count distribution match REAL and
whose diversity is preserved.

Greedy realization: build the set one record at a time, scoring each candidate by
    val_i = alpha * critic_coherence_i  +  codes_i . (real_prev - selected_prev)
i.e. prefer coherent records that ALSO carry currently UNDER-represented codes
(relative to real). This pulls selected marginals toward real and keeps rare codes
-> diversity preserved. alpha trades coherence vs distribution-match.

Compares A (unguided) / B_naive (top-K) / Constrained, on held-out critic-B +
fidelity + modality-count match + diversity (coverage, pairwise similarity).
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


def code_matrix(recs):
    M = np.zeros((len(recs), VOCAB), dtype=np.float32)
    for i, r in enumerate(recs):
        for m in MODS:
            for c in r[m]:
                M[i, c] = 1.0
    return M


def constrained_select(pool, scoresA, real_prev, M, alpha):
    """greedy: val_i = alpha*coherence_i + codes_i . (real_prev - cur_prev)."""
    CM = code_matrix(pool)                       # [N, VOCAB]
    N = len(pool)
    cur = np.zeros(VOCAB, dtype=np.float32)
    chosen = []
    avail = np.ones(N, dtype=bool)
    sA = np.asarray(scoresA, dtype=np.float32)
    for step in range(M):
        n = len(chosen)
        cur_prev = cur / max(1, n)
        gap = real_prev - cur_prev               # under-represented codes -> positive
        cov = CM @ gap                           # [N] coverage bonus
        val = alpha * sA + cov
        val[~avail] = -1e30
        i = int(np.argmax(val))
        chosen.append(i); avail[i] = False
        cur += CM[i]
    return [pool[i] for i in chosen]


def coverage(recs):
    s = set()
    for r in recs:
        for m in MODS:
            s.update(r[m])
    return len(s)


def mean_pairwise_jaccard(recs, rng, n=400):
    if len(recs) < 2:
        return float("nan")
    sets = [set().union(*[set(r[m]) for m in MODS]) for r in recs]
    sims = []
    for _ in range(n):
        i, j = rng.sample(range(len(recs)), 2)
        a, b = sets[i], sets[j]
        sims.append(len(a & b) / max(1, len(a | b)))
    return float(np.mean(sims))


def metrics(recs, critB, real_prev, pairs, device, rng):
    return {"criticB_heldout": round(float(score(critB, recs, device).mean()), 4),
            "fidelity": round(fidelity(recs, real_prev), 4),
            "impossible_rate": round(impossible_rate(recs, pairs), 4),
            "coverage_distinct_codes": coverage(recs),
            "mean_pairwise_jaccard": round(mean_pairwise_jaccard(recs, rng), 4),
            "avg_counts": avg_counts(recs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pool", type=int, default=2000)
    ap.add_argument("--select", type=int, default=400)        # size of selected cohort
    ap.add_argument("--alphas", default="1,3,10,30")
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
    # real-data reference for diversity
    real_ref = {"criticB": round(realB, 4), "coverage": coverage(real_test[:args.select]),
                "mean_pairwise_jaccard": round(mean_pairwise_jaccard(real_test, rng), 4)}
    print(f"critics done. critB(real)={realB:.4f} real_ref={real_ref}  [{time.time()-t0:.0f}s]", flush=True)

    results = {}
    for N, ck in CKPTS.items():
        c = torch.load(os.path.join(OUTDIR, ck), map_location=device)
        gpt = GPT(**c["cfg"]).to(device); gpt.load_state_dict(c["model"]); gpt.eval()
        pool = generate(gpt, None, args.pool, device, gamma=0.0, bs=256)
        sA = score(critA, pool, device)
        A = metrics(pool, critB, real_prev, pairs, device, rng)
        order = np.argsort(-sA)
        Bnaive = metrics([pool[i] for i in order[:args.select]], critB, real_prev, pairs, device, rng)
        cons = {}
        for al in [float(x) for x in args.alphas.split(",")]:
            sel = constrained_select(pool, sA, real_prev, args.select, al)
            cons[f"alpha={al}"] = metrics(sel, critB, real_prev, pairs, device, rng)
            r = cons[f"alpha={al}"]
            print(f"  N={N} constrained a={al}: critB={r['criticB_heldout']} fid={r['fidelity']} "
                  f"cov={r['coverage_distinct_codes']} jac={r['mean_pairwise_jaccard']}  [{time.time()-t0:.0f}s]", flush=True)
        results[f"N={N}"] = {"A_pool": A, "B_naive_topK": Bnaive, "Constrained": cons}
        print(f"  N={N}: A critB={A['criticB_heldout']}(fid{A['fidelity']},cov{A['coverage_distinct_codes']}) | "
              f"B_naive critB={Bnaive['criticB_heldout']}(fid{Bnaive['fidelity']},cov{Bnaive['coverage_distinct_codes']})  [{time.time()-t0:.0f}s]", flush=True)

    res = {"critB_real_test": round(realB, 4), "real_ref": real_ref, "select": args.select,
           "results": results, "runtime_s": round(time.time() - t0, 1)}
    print("\n===== G11 CONSTRAINED SELECTION =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g11_constrained_selection.json"), "w"), indent=2)

    print("\n--- read (does constrained keep coherence of B_naive but recover fidelity/diversity?) ---", flush=True)
    for N, r in results.items():
        b = r["B_naive_topK"]
        # pick the constrained alpha with best fidelity among those within 0.05 critB of B_naive
        good = [(k, v) for k, v in r["Constrained"].items() if v["criticB_heldout"] >= b["criticB_heldout"] - 0.05]
        pick = max(good, key=lambda kv: kv[1]["fidelity"]) if good else max(r["Constrained"].items(), key=lambda kv: kv[1]["criticB_heldout"])
        v = pick[1]
        print(f"{N}: B_naive critB={b['criticB_heldout']} fid={b['fidelity']} cov={b['coverage_distinct_codes']} jac={b['mean_pairwise_jaccard']} | "
              f"Constrained[{pick[0]}] critB={v['criticB_heldout']} fid={v['fidelity']} cov={v['coverage_distinct_codes']} jac={v['mean_pairwise_jaccard']}", flush=True)


if __name__ == "__main__":
    main()
