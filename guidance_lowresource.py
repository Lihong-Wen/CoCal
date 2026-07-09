"""
G6 — THE make-or-break: does coherence guidance CLOSE the low-resource gap,
without gaming, in the regime (N=500/2k) where headroom is large (G5)?

Guidance = FUDGE-style gradient-reranked top-K. At each AR step we take the LM's
own top-K candidates (incl. the end token), then reorder ONLY those K by the
coherence critic's gradient (g[:, specials]=0 so it never touches the end token).
=> the LM controls density and when-to-stop; the critic only picks the more
coherent option among already-plausible ones. Structurally avoids the gamma=20
"pile on codes" Goodhart we saw on the 40k model.

Rigor (3 independent checks):
  - held-out critic-B (trained on data DISJOINT from guidance critic-A) — does
    guided gen rise toward real for a critic that never shaped the guidance?
  - fidelity (per-code prevalence Pearson) must not collapse.
  - impossible-pair rate (rule-based, NOT a critic) — the true anti-Goodhart signal.

PASS = some lambda>0 raises held-out critic-B meaningfully toward real AND keeps
fidelity AND does not inflate impossible-pairs.
"""
import os, sys, json, time, random, argparse
from _env import ROOT
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import (GPT, load_visit_codes, rec_to_seq, train as train_ar,
                            prevalence, SP, CAP, RANGES, MODS, VOCAB, MAXLEN)
from guided_decode import Critic, multihot_batch, build_impossible_pairs, impossible_rate
from discriminator_control import train_disc, score, make_corrupted

OUTDIR = ROOT
GUIDE_MODS = {"drug", "proc", "lab"}     # diag = context, generated unguided
EPOCHS_BY_N = {500: 40, 2000: 25}


def generate_fudge(gpt, criticA, n, device, lam=0.0, topk=20, bs=256, temp=1.0):
    """Gradient-reranked top-K sampler. lam=0 -> plain top-K sampling (unguided
    baseline at the SAME truncation, so only guidance differs)."""
    gpt.eval()
    out = []
    for s0 in range(0, n, bs):
        B = min(bs, n - s0); bidx = torch.arange(B, device=device)
        buf = torch.full((B, MAXLEN), SP["pad"], dtype=torch.long, device=device); buf[:, 0] = SP["bos"]
        length = torch.ones(B, dtype=torch.long, device=device)
        partial = torch.zeros(B, VOCAB, device=device)
        recs = [{m: [] for m in MODS} for _ in range(B)]
        for m in MODS:
            lo, hi = RANGES[m]; end_id = SP[f"{m}_end"]
            buf[bidx, length] = SP[f"{m}_start"]; length += 1
            active = torch.ones(B, dtype=torch.bool, device=device)
            use_g = lam > 0 and m in GUIDE_MODS
            for _step in range(CAP[m]):
                if not bool(active.any()):
                    break
                Lmax = int(length.max())
                with torch.no_grad():
                    lm = gpt(buf[:, :Lmax])[bidx, length - 1] / temp
                mask = torch.full((B, VOCAB), float("-inf"), device=device)
                mask[:, lo:hi + 1] = 0.0; mask[:, end_id] = 0.0
                lm = lm + mask
                lm[partial.bool()] = float("-inf")
                kk = min(topk, hi - lo + 2)
                tv, ti = lm.topk(kk, dim=1)                 # LM's top-K (incl end if plausible)
                if use_g:
                    x = partial.clone().requires_grad_(True)
                    g = torch.autograd.grad(criticA(x).sum(), x)[0]
                    g[:, :17] = 0.0                          # never touch special tokens (end)
                    sc = tv + lam * g.gather(1, ti)         # rerank ONLY within top-K
                else:
                    sc = tv
                p = torch.softmax(sc, -1)
                ci = torch.multinomial(p, 1).squeeze(1)
                nxt = ti.gather(1, ci.unsqueeze(1)).squeeze(1)
                writ = active & (nxt != end_id)
                wi = writ.nonzero(as_tuple=True)[0]
                if wi.numel():
                    partial[wi, nxt[wi]] = 1.0
                    buf[wi, length[wi]] = nxt[wi]; length[wi] += 1
                    for b in wi.tolist():
                        recs[b][m].append(int(nxt[b]))
                active = active & (nxt != end_id)
            buf[bidx, length] = end_id; length += 1
        out.extend(recs)
    return out


def fidelity(recs, real_prev):
    gp = prevalence(recs)
    keep = (real_prev > 0) | (gp > 0)
    return float(np.corrcoef(real_prev[keep], gp[keep])[0, 1])


def avg_counts(recs):
    return {m: round(float(np.mean([len(r[m]) for r in recs])), 2) for m in MODS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sizes", default="500,2000")
    ap.add_argument("--lams", default="0,2,5,10")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--critic_train", type=int, default=10000)   # per critic (A,B disjoint)
    ap.add_argument("--critic_epochs", type=int, default=14)
    ap.add_argument("--n_gen", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    print(f"device={device}", flush=True)

    pool = load_visit_codes("train", 40000, rng)
    real_test = load_visit_codes("test", 3000, rng)
    real_prev = prevalence(real_test)
    print(f"pool={len(pool)} test={len(real_test)}  [{time.time()-t0:.0f}s]", flush=True)

    # disjoint critics: A (guidance) on pool[:K], B (held-out eval) on pool[K:2K]
    K = args.critic_train
    A_real, B_real = pool[:K], pool[K:2 * K]
    critA = train_disc(A_real, make_corrupted(A_real, rng), device, args.critic_epochs, 256, seed=1, tag="critA", t0=t0)
    critB = train_disc(B_real, make_corrupted(B_real, rng), device, args.critic_epochs, 256, seed=2, tag="critB", t0=t0)
    pairs = build_impossible_pairs(pool, n_pairs=50)
    realB = float(score(critB, real_test, device).mean())
    real_imp = impossible_rate(real_test, pairs)
    print(f"critics done. critB(real_test)={realB:.4f}, real impossible-rate={real_imp:.4f}  [{time.time()-t0:.0f}s]", flush=True)

    results = {}
    for N in [int(x) for x in args.sizes.split(",")]:
        seqs = [rec_to_seq(r) for r in pool[:N]]
        gpt = GPT(d=256, layers=4, heads=4).to(device)
        train_ar(gpt, seqs, device, EPOCHS_BY_N.get(N, 20), 64, 3e-4, t0)
        torch.save({"model": gpt.state_dict(), "cfg": {"d": 256, "layers": 4, "heads": 4}},
                   os.path.join(OUTDIR, f"g6_ar_N{N}.pt"))
        rows = []
        for lam in [float(x) for x in args.lams.split(",")]:
            gen = generate_fudge(gpt, critA, args.n_gen, device, lam=lam, topk=args.topk)
            rows.append({
                "lambda": lam,
                "criticB_heldout": round(float(score(critB, gen, device).mean()), 4),
                "criticA_guide": round(float(score(critA, gen, device).mean()), 4),
                "fidelity": round(fidelity(gen, real_prev), 4),
                "impossible_rate": round(impossible_rate(gen, pairs), 4),
                "avg_counts": avg_counts(gen),
            })
            r = rows[-1]
            print(f"  N={N} lam={lam}: critB={r['criticB_heldout']} critA={r['criticA_guide']} "
                  f"fid={r['fidelity']} imp={r['impossible_rate']}  [{time.time()-t0:.0f}s]", flush=True)
        results[f"N={N}"] = rows

    res = {"critB_real_test": round(realB, 4), "real_impossible_rate": round(real_imp, 4),
           "results": results, "topk": args.topk, "n_gen": args.n_gen,
           "runtime_s": round(time.time() - t0, 1)}
    print("\n===== G6 GUIDANCE @ LOW-RESOURCE =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g6_guidance_lowresource.json"), "w"), indent=2)

    # verdict per N: best lambda>0 that raises held-out critic-B vs unguided, keeps
    # fidelity>=0.95, and does not inflate impossible-rate vs unguided.
    print("\n--- verdict ---", flush=True)
    for N, rows in results.items():
        base = rows[0]
        best = None
        for r in rows[1:]:
            dB = r["criticB_heldout"] - base["criticB_heldout"]
            ok = dB >= 0.03 and r["fidelity"] >= 0.95 and r["impossible_rate"] <= base["impossible_rate"] + 0.02
            if ok and (best is None or dB > best[1]):
                best = (r["lambda"], dB)
        if best:
            closed = best[1] / max(1e-9, realB - base["criticB_heldout"])
            print(f"{N}: PASS lam={best[0]} dCritB=+{best[1]:.3f} (closes {closed*100:.0f}% of gap toward real), fidelity ok, no Goodhart", flush=True)
        else:
            print(f"{N}: FAIL — no lambda raised held-out critic-B >=0.03 while keeping fidelity & not inflating impossible-rate", flush=True)


if __name__ == "__main__":
    main()
