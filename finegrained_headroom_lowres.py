"""
G7 pre-check — at low resource, is the incoherence "wrong codes within a modality"
(fixable by content-guidance) or "wrong modality structure/counts" (NOT fixable
by content-guidance under a fixed-structure design)?

Decompose the low-resource gap with THREE detectors on the same real data:
  - C_whole : real vs whole-modality-swap   -> total per-record incoherence
  - C_fine  : real vs single-code SAME-modality anti-fit swap (count & modality
              invariant; the G4 axis, generalized to drug/proc/lab) -> WITHIN-
              modality wrong-code component
  - count-clf: logistic reg on the 4 per-record modality counts only -> STRUCTURAL
              (count/mix) component

Read on AR generators at N in {500, 2000, 40000} (reuse G6/G3 checkpoints):
  - C_fine AUROC high  -> within-modality coherence headroom -> content-guidance viable.
  - C_fine low but count-clf high -> low-res gap is structural -> reframe to structure-guidance.
"""
import os, sys, json, time, random, argparse
from _env import ROOT
from collections import defaultdict
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, prevalence, MODS, RANGES, VOCAB
from guided_decode import generate
from discriminator_control import train_disc, score, auroc, make_corrupted

OUTDIR = ROOT
GUIDE = ["drug", "proc", "lab"]          # diag = context, not corrupted
CKPTS = {500: "g6_ar_N500.pt", 2000: "g6_ar_N2000.pt", 40000: "g3_ar_ckpt.pt"}


def build_codiag(visits):
    """code -> set of co-occurring diagnoses; per-modality frequency bands."""
    codiag, freq = defaultdict(set), defaultdict(int)
    for r in visits:
        D = set(r["diag"])
        for m in GUIDE:
            for c in r[m]:
                freq[c] += 1; codiag[c] |= D
    band, band_codes = {}, defaultdict(list)
    for m in GUIDE:
        lo, hi = RANGES[m]
        codes_m = sorted([c for c in freq if lo <= c <= hi], key=lambda c: -freq[c])
        for i, c in enumerate(codes_m):
            b = (m, min(9, int(i * 10 / max(1, len(codes_m)))))
            band[c] = b; band_codes[b].append(c)
    return codiag, band, band_codes


def make_fine_corrupted(reals, codiag, band, band_codes, rng):
    """Replace ONE code in a random guide-modality with a same-band, indication-
    mismatched code of the SAME modality (count + modality preserved)."""
    out = []
    for r in reals:
        opts = [m for m in GUIDE if any(x in band for x in r[m])]
        if not opts:
            continue
        m = rng.choice(opts)
        cands_in = [x for x in r[m] if x in band]
        c = cands_in[rng.randrange(len(cands_in))]
        D, present = set(r["diag"]), set(r[m])
        pool_b = band_codes[band[c]]
        pick = None
        for _ in range(30):
            cc = pool_b[rng.randrange(len(pool_b))]
            if cc in present:
                continue
            if codiag[cc].isdisjoint(D):
                pick = cc; break
        if pick is None:
            for _ in range(30):
                cc = pool_b[rng.randrange(len(pool_b))]
                if cc not in present:
                    pick = cc; break
        if pick is None:
            continue
        rec = {k: list(r[k]) for k in MODS}
        rec[m] = [x for x in rec[m] if x != c] + [pick]
        out.append(rec)
    return out


def count_clf_auroc(real, gen):
    """can you tell real from gen using ONLY the 4 per-record modality counts?"""
    def cm(recs):
        return np.array([[len(r[m]) for m in MODS] for r in recs], float)
    X = np.r_[cm(real), cm(gen)]
    y = np.r_[np.ones(len(real)), np.zeros(len(gen))]
    lr = LogisticRegression(max_iter=1000).fit(X, y)
    return float(roc_auc_score(y, lr.predict_proba(X)[:, 1]))


def avg_counts(recs):
    return {m: round(float(np.mean([len(r[m]) for r in recs])), 2) for m in MODS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--critic_train", type=int, default=15000)
    ap.add_argument("--critic_epochs", type=int, default=14)
    ap.add_argument("--n_gen", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    print(f"device={device}", flush=True)

    pool = load_visit_codes("train", 40000, rng)
    real_test = load_visit_codes("test", 3000, rng)
    cr = pool[:args.critic_train]
    print(f"pool={len(pool)} test={len(real_test)} critic_train={len(cr)}  [{time.time()-t0:.0f}s]", flush=True)

    C_whole = train_disc(cr, make_corrupted(cr, rng), device, args.critic_epochs, 256, seed=1, tag="C_whole", t0=t0)
    codiag, band, band_codes = build_codiag(cr)
    fine_neg = make_fine_corrupted(cr, codiag, band, band_codes, rng)
    C_fine = train_disc(cr[:len(fine_neg)], fine_neg, device, args.critic_epochs, 256, seed=2, tag="C_fine", t0=t0)
    print(f"critics trained (C_fine neg n={len(fine_neg)})  [{time.time()-t0:.0f}s]", flush=True)
    # sanity: each critic on its OWN corruption (held-out real_test)
    wc_te = make_corrupted(real_test, rng)
    fc_te = make_fine_corrupted(real_test, codiag, band, band_codes, rng)
    san = {"C_whole_auroc_on_wholeCorrupt": round(auroc(C_whole, real_test, wc_te, device), 4),
           "C_fine_auroc_on_fineCorrupt": round(auroc(C_fine, real_test, fc_te, device), 4)}
    print(f"sanity: {san}  [{time.time()-t0:.0f}s]", flush=True)

    rows = []
    for N, ck in CKPTS.items():
        path = os.path.join(OUTDIR, ck)
        c = torch.load(path, map_location=device)
        gpt = GPT(**c["cfg"]).to(device); gpt.load_state_dict(c["model"]); gpt.eval()
        gen = generate(gpt, None, args.n_gen, device, gamma=0.0, bs=256)
        row = {
            "N": N,
            "C_whole_auroc(real|gen)": round(auroc(C_whole, real_test, gen, device), 4),
            "C_fine_auroc(real|gen)": round(auroc(C_fine, real_test, gen, device), 4),
            "count_clf_auroc(real|gen)": round(count_clf_auroc(real_test, gen), 4),
            "avg_counts": avg_counts(gen),
        }
        rows.append(row)
        print(f"  N={N}: whole={row['C_whole_auroc(real|gen)']} fine={row['C_fine_auroc(real|gen)']} "
              f"count={row['count_clf_auroc(real|gen)']}  [{time.time()-t0:.0f}s]", flush=True)

    res = {"sanity": san, "real_avg_counts": avg_counts(real_test), "rows": rows,
           "runtime_s": round(time.time() - t0, 1)}
    print("\n===== G7 FINE-GRAINED HEADROOM @ LOW-RESOURCE =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g7_finegrained_headroom.json"), "w"), indent=2)

    print("\n--- read ---", flush=True)
    for r in rows:
        w, f, c = r["C_whole_auroc(real|gen)"], r["C_fine_auroc(real|gen)"], r["count_clf_auroc(real|gen)"]
        verdict = ("within-modality headroom EXISTS -> content-guidance viable" if f >= 0.65
                   else "fine headroom small; gap is structural" if c >= 0.65
                   else "little headroom on either")
        print(f"N={r['N']}: whole={w} fine={f} count={c} -> {verdict}", flush=True)


if __name__ == "__main__":
    main()
