"""
G9 — guidance ladder rung C: fixed-structure block-Gibbs refinement.
Compares A (unguided) vs B (best-of-N = top-K critic filtering; Coogee-style post-hoc) vs
C (in-generation refinement) on the SAME held-out critic-B.

C = structure-decoupled content guidance:
  stage 1: unguided AR draft -> fixes counts {n_diag,n_drug,n_proc,n_lab}, mix, stop.
  stage 2: block-Gibbs over guide modalities {drug,proc,lab} for `rounds` passes:
           clear modality m, regenerate EXACTLY n_m codes left-to-right, each code
           = gradient-reranked top-K of the LM (LM proposes plausible codes given
           left context; the whole-record critic reranks toward coherence). diag is
           context (never regenerated). Counts & modality-mix are LOCKED by
           construction -> the gameable axes that collapsed fidelity in G6 are gone;
           the critic can ONLY change WHICH codes fill fixed slots. Later modalities
           in a round see updated earlier ones (proper block-Gibbs).

Why C should beat B: B is capped by the LM's best of N samples (and costs Nx
generation); C MODIFIES records -> can exceed the LM's best, at 1x generation, with
no selection bias. C's clearest win = N=500 (most constrained) + efficiency.

NOTE: heavy (rounds x modalities x slots AR forwards per record). Run on GPU.
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, prevalence, SP, RANGES, MODS, VOCAB
from guided_decode import generate, build_impossible_pairs, impossible_rate
from discriminator_control import train_disc, score, make_corrupted
from ladder_ab import fidelity, avg_counts

OUTDIR = ROOT
CKPTS = {500: "g6_ar_N500.pt", 2000: "g6_ar_N2000.pt"}
GUIDE = ["drug", "proc", "lab"]


def _pad(seqs, device):
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), SP["pad"], dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s, device=device)
    return x, torch.tensor([len(s) for s in seqs], device=device)


def _prefix(cur, m_target, s):
    """token seq = bos + diag_seg + (modalities before m_target, full) + m_start + cur[m][:s]"""
    seq = [SP["bos"]]
    for mm in MODS:
        seq.append(SP[f"{mm}_start"])
        if mm == m_target:
            seq.extend(cur[mm][:s])
            return seq
        seq.extend(cur[mm]); seq.append(SP[f"{mm}_end"])
    return seq


def _partial(cur, m_target, s):
    """record the critic scores: diag + other modalities (current) + m_target[:s]."""
    return {mm: (cur[mm][:s] if mm == m_target else cur[mm]) for mm in MODS}


def multihot_rows(recs, device):
    from guided_decode import multihot_batch
    return multihot_batch(recs, list(range(len(recs))), device)


def gibbs_refine(gpt, criticA, drafts, device, rounds=3, topk=20, lam=5.0, bs=128):
    gpt.eval()
    out = []
    for s0 in range(0, len(drafts), bs):
        chunk = [{m: list(r[m]) for m in MODS} for r in drafts[s0:s0 + bs]]
        nmod = {m: [len(r[m]) for r in chunk] for m in GUIDE}
        for _round in range(rounds):
            for m in GUIDE:
                lo, hi = RANGES[m]
                counts = nmod[m]
                for i in range(len(chunk)):
                    chunk[i][m] = []                      # clear, regenerate exactly n_m
                maxn = max(counts) if counts else 0
                for s in range(maxn):
                    active = [i for i in range(len(chunk)) if counts[i] > s]
                    if not active:
                        continue
                    with torch.no_grad():
                        x, lens = _pad([_prefix(chunk[i], m, s) for i in active], device)
                        logits = gpt(x)[torch.arange(len(active), device=device), lens - 1]
                    parts = [_partial(chunk[i], m, s) for i in active]
                    xc = multihot_rows(parts, device).requires_grad_(True)
                    g = torch.autograd.grad(criticA(xc).sum(), xc)[0]; g[:, :17] = 0.0
                    mask = torch.full_like(logits, float("-inf")); mask[:, lo:hi + 1] = 0.0
                    lm = logits + mask
                    for a, i in enumerate(active):
                        for c in chunk[i][m]:
                            lm[a, c] = float("-inf")      # no repeat within modality this pass
                    kk = min(topk, hi - lo + 1)
                    tv, ti = lm.topk(kk, dim=1)
                    sc = tv + lam * g.gather(1, ti)
                    p = torch.softmax(sc, -1)
                    ci = torch.multinomial(p, 1).squeeze(1)
                    nxt = ti.gather(1, ci.unsqueeze(1)).squeeze(1)
                    for a, i in enumerate(active):
                        chunk[i][m].append(int(nxt[a]))
        out.extend(chunk)
    return out


def metrics(recs, critB, real_prev, pairs, device):
    return {"criticB_heldout": round(float(score(critB, recs, device).mean()), 4),
            "fidelity": round(fidelity(recs, real_prev), 4),
            "impossible_rate": round(impossible_rate(recs, pairs), 4),
            "avg_counts": avg_counts(recs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pool", type=int, default=2000)
    ap.add_argument("--n_refine", type=int, default=600)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--lams", default="2,5,10")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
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
        drafts = generate(gpt, None, args.pool, device, gamma=0.0, bs=256)
        sub = drafts[:args.n_refine]
        # A (unguided, on the refine subset for a paired A-vs-C comparison)
        A = metrics(sub, critB, real_prev, pairs, device)
        # B (selection): top-10% of full pool by critic-A (best-of-~10; top-K critic filtering)
        sA = score(critA, drafts, device)
        topk_idx = list(np.argsort(-sA)[:max(50, len(drafts) // 10)])
        B = metrics([drafts[i] for i in topk_idx], critB, real_prev, pairs, device)
        # C (Gibbs refine the SAME subset), lambda sweep
        C = {}
        for lam in [float(x) for x in args.lams.split(",")]:
            ref = gibbs_refine(gpt, critA, sub, device, rounds=args.rounds, topk=args.topk, lam=lam, bs=args.bs)
            C[f"lam={lam}"] = metrics(ref, critB, real_prev, pairs, device)
            print(f"  N={N} C lam={lam}: critB={C[f'lam={lam}']['criticB_heldout']} "
                  f"fid={C[f'lam={lam}']['fidelity']}  [{time.time()-t0:.0f}s]", flush=True)
        results[f"N={N}"] = {"A_unguided": A, "B_select_top10pct": B, "C_gibbs": C}
        print(f"  N={N}: A critB={A['criticB_heldout']}(fid{A['fidelity']}) | "
              f"B critB={B['criticB_heldout']}(fid{B['fidelity']})  [{time.time()-t0:.0f}s]", flush=True)

    res = {"critB_real_test": round(realB, 4), "rounds": args.rounds, "results": results,
           "runtime_s": round(time.time() - t0, 1)}
    print("\n===== G9 LADDER A/B/C =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g9_ladder_C.json"), "w"), indent=2)

    print("\n--- read (does C beat B on held-out critic-B, keeping fidelity?) ---", flush=True)
    for N, r in results.items():
        A, B = r["A_unguided"], r["B_select_top10pct"]
        bestC = max(r["C_gibbs"].items(), key=lambda kv: kv[1]["criticB_heldout"] if kv[1]["fidelity"] >= 0.95 else -1)
        cb = bestC[1]
        print(f"{N}: A={A['criticB_heldout']}(fid{A['fidelity']}) "
              f"B={B['criticB_heldout']}(fid{B['fidelity']}) "
              f"C[{bestC[0]}]={cb['criticB_heldout']}(fid{cb['fidelity']}) "
              f"-> C {'BEATS' if cb['criticB_heldout'] > B['criticB_heldout'] and cb['fidelity'] >= 0.95 else 'does NOT beat'} B", flush=True)


if __name__ == "__main__":
    main()
