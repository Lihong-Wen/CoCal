"""
Coherence-gap eval of the PUBLISHED PromptEHR baseline on MIMIC-III.
Consumes promptehr_mimic3_run.py's saved records (real/real_train/synth) and applies
OUR endogenous coherence recipe (eval_pipeline) + ensemble distribution-matching
selection (reimpl of g14, parameterized for PromptEHR's vocab). Run in llmdt:
  python aaai/code/promptehr_mimic3_eval.py --rec aaai/promptehr_mimic3_records_smoke.pkl

Answers: (1) does the published PromptEHR have a cross-modal coherence gap on its OWN
real-vs-synth?  (2) does ensemble dist-match selection recover it (toward real)?
"""
import os, sys, json, pickle, random, argparse
from _env import ROOT
import numpy as np
import torch
from scipy.stats import ks_2samp, wasserstein_distance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_pipeline import (train_critic, cscore, _corrupt, _mh_matrix, prevalence,
                           evaluate_generator, pairwise_jaccard, coverage)


def offsetter(order, vocab_sizes):
    off, offsets = 0, {}
    for m in order:
        offsets[m] = off; off += vocab_sizes[m]
    return offsets, off


def offset_recs(recs, order, offsets):
    return [{m: [int(c) + offsets[m] for c in r[m]] for m in order} for r in recs]


def ens_score(critics, recs, mods, vocab, device):
    return np.mean([cscore(c, recs, mods, vocab, device) for c in critics], axis=0)


def dist_match_select(pool, sA, real_scores, real_prev, M, mods, vocab, n_bins=10):
    """faithful reimpl of g14 dist_match_select, parameterized by mods/vocab."""
    CM = _mh_matrix(pool, mods, vocab).numpy()
    N = len(pool)
    edges = np.quantile(real_scores, np.linspace(0, 1, n_bins + 1)).astype(float)
    edges[0], edges[-1] = -1e9, 1e9
    pbin = np.clip(np.digitize(sA, edges) - 1, 0, n_bins - 1)
    quota = np.full(n_bins, M // n_bins); quota[: M - int(quota.sum())] += 1
    cur = np.zeros(vocab, dtype=np.float32)
    chosen, avail = [], np.ones(N, dtype=bool)
    for _ in range(M):
        gap = real_prev - cur / max(1, len(chosen))
        cov = CM @ gap
        mask = avail & (quota[pbin] > 0)
        if not mask.any():
            mask = avail
        i = int(np.argmax(np.where(mask, cov, -1e30)))
        chosen.append(i); avail[i] = False; quota[pbin[i]] -= 1; cur += CM[i]
    return [pool[i] for i in chosen]


def ks_wass(critB, recs, realB_scores, mods, vocab, device):
    s = cscore(critB, recs, mods, vocab, device)
    return (round(float(ks_2samp(s, realB_scores).statistic), 4),
            round(float(wasserstein_distance(s, realB_scores)), 4),
            round(float(s.mean()), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=os.path.join(ROOT, "promptehr_mimic3_records.pkl"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--select", type=int, default=0, help="dist-match cohort size (0=auto)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="PromptEHR_MIMIC3", help="generator label in output")
    args = ap.parse_args()
    rng = random.Random(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)

    d = pickle.load(open(args.rec, "rb"))
    order, vsz = d["order"], d["vocab_sizes"]
    offsets, VOCAB = offsetter(order, vsz)
    mods = order
    synth = offset_recs(d["synth"], order, offsets)
    real_test = offset_recs(d["real"], order, offsets)
    if d.get("real_train"):
        real_train = offset_recs(d["real_train"], order, offsets)
    else:                                    # smoke pkl: split 'real' disjointly
        rr = list(real_test); rng.shuffle(rr); h = len(rr) // 2
        real_train, real_test = rr[:h], rr[h:]
    print(f"VOCAB={VOCAB} | real_train={len(real_train)} real_test={len(real_test)} synth={len(synth)}", flush=True)

    # ---- Stage 1: single-critic core coherence gap (does PromptEHR have one?) ----
    core = evaluate_generator(real_train, real_test, synth, mods, VOCAB, device, name=args.name)
    print("\n[Stage 1] single-critic coherence gap:", flush=True)
    print(json.dumps(core, indent=2), flush=True)

    # ---- Stage 2: ensemble (3 critics) + held-out critic-B + dist-match selection ----
    nthird = max(1, len(real_train) // 4)
    ens = [train_critic(real_train[i * nthird:(i + 1) * nthird],
                        _corrupt(real_train[i * nthird:(i + 1) * nthird], mods, rng),
                        mods, VOCAB, device, seed=10 + i) for i in range(3)]
    critB = train_critic(real_train[3 * nthird:], _corrupt(real_train[3 * nthird:], mods, rng),
                         mods, VOCAB, device, seed=99)
    real_ens = ens_score(ens, real_test, mods, VOCAB, device)
    realB = cscore(critB, real_test, mods, VOCAB, device)
    real_prev = prevalence(real_test, mods, VOCAB)
    M = args.select or min(len(real_test), len(synth), 1000)

    sEns = ens_score(ens, synth, mods, VOCAB, device)
    dm = dist_match_select(synth, sEns, real_ens, real_prev, M, mods, VOCAB)

    realB_mean = float(realB.mean())
    ks_raw, w_raw, syn_b = ks_wass(critB, synth, realB, mods, VOCAB, device)
    ks_dm, w_dm, dm_b = ks_wass(critB, dm, realB, mods, VOCAB, device)
    stage2 = {
        "critB_real": round(realB_mean, 4), "ensemble_real": round(float(real_ens.mean()), 4),
        "select_M": M,
        "raw":        {"critB_synth": syn_b, "gap": round(realB_mean - syn_b, 4), "KS": ks_raw, "Wass": w_raw,
                       "fid": round(float(np.corrcoef(real_prev, prevalence(synth, mods, VOCAB))[0, 1]), 4),
                       "jac": round(pairwise_jaccard(synth, mods, rng), 4)},
        "dist_match": {"critB_synth": dm_b, "gap": round(realB_mean - dm_b, 4), "KS": ks_dm, "Wass": w_dm,
                       "fid": round(float(np.corrcoef(real_prev, prevalence(dm, mods, VOCAB))[0, 1]), 4),
                       "jac": round(pairwise_jaccard(dm, mods, rng), 4)},
        "real_jac": round(pairwise_jaccard(real_test, mods, rng), 4),
    }
    print("\n[Stage 2] ensemble + dist-match (held-out critic-B):", flush=True)
    print(json.dumps(stage2, indent=2), flush=True)

    out = {"core": core, "ensemble_distmatch": stage2, "meta": d.get("meta", {}), "VOCAB": VOCAB}
    outp = args.rec.replace(".pkl", "_eval.json")
    json.dump(out, open(outp, "w"), indent=2)
    print(f"\nsaved {outp}", flush=True)
    print(f"\n=> PromptEHR coherence gap (single-critic) = {core['coherence_gap']}; "
          f"held-out raw gap = {stage2['raw']['gap']} -> dist-match gap = {stage2['dist_match']['gap']}", flush=True)


if __name__ == "__main__":
    main()
