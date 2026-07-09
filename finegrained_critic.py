"""
G4 — fine-grained, single-axis coherence critic (INDICATION axis: diag <-> drug).

Whole-record critic (G1/G3) corrupts by swapping an ENTIRE modality -> it learns
gross cross-modal breaks but is blunt to single-code contradictions (G1 injected
drop only 0.05) and its gradient games density (Goodhart). Here the corruption is
SURGICAL: replace ONE drug with a same-frequency-band but indication-mismatched
drug (its historical co-occurring diagnoses are disjoint from this record's diags).

  - code count is IDENTICAL (one out, one in) -> density/count perfectly neutral.
  - replacement matched on marginal frequency -> can't cheat on "rare drug = fake".
  - so a high AUROC means the critic learned genuine conditional indication
    structure ("given these diagnoses, this drug doesn't belong").

Reports, head-to-head on the SAME real/generated eval sets:
  C_fine  vs  C_whole  on  (real vs own-corruption)  and  (real vs generated=headroom).
Question 1: can a critic detect a single mis-indicated drug? (whole critic can't)
Question 2: does the fine critic find MORE headroom on generated samples than the
            whole-record critic's modest 0.561?
"""
import os, sys, json, time, random, argparse
from _env import ROOT
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guided_decode import (Critic, multihot_batch, corrupt, generate,
                              load_visit_codes, MODS, RANGES, VOCAB)
from discriminator_control import train_disc, score, auroc
from ar_backbone import GPT

OUTDIR = ROOT
N_FREQ_BINS = 10


def build_indication_resources(visits):
    """drug -> set of co-occurring diagnoses; drug -> frequency-band id; band -> drugs."""
    drug_freq = defaultdict(int)
    drug_codiag = defaultdict(set)
    for r in visits:
        D = set(r["diag"])
        for d in r["drug"]:
            drug_freq[d] += 1
            drug_codiag[d] |= D
    drugs = sorted(drug_freq, key=lambda d: -drug_freq[d])
    band = {}
    band_drugs = defaultdict(list)
    n = len(drugs)
    for i, d in enumerate(drugs):
        b = min(N_FREQ_BINS - 1, int(i * N_FREQ_BINS / max(1, n)))
        band[d] = b
        band_drugs[b].append(d)
    return drug_codiag, band, band_drugs


def make_fine_corrupted(reals, drug_codiag, band, band_drugs, rng):
    """Replace ONE drug with a same-band, indication-mismatched drug. Skip if no drug."""
    out = []
    for r in reals:
        # only consider drugs seen in training (have a frequency band); test sets
        # may contain train-unseen drugs.
        drugs_in_band = [x for x in r["drug"] if x in band]
        if not drugs_in_band:
            continue
        d = drugs_in_band[rng.randrange(len(drugs_in_band))]
        D = set(r["diag"])
        present = set(r["drug"])
        cands = band_drugs[band[d]]
        pick = None
        for _ in range(30):                       # prefer a true anti-fit replacement
            c = cands[rng.randrange(len(cands))]
            if c in present:
                continue
            if drug_codiag[c].isdisjoint(D):
                pick = c; break
        if pick is None:                          # fallback: any same-band drug not present
            for _ in range(30):
                c = cands[rng.randrange(len(cands))]
                if c not in present:
                    pick = c; break
        if pick is None:
            continue
        rec = {m: list(r[m]) for m in MODS}
        rec["drug"] = [x for x in rec["drug"] if x != d] + [pick]
        out.append(rec)
    return out


def count_baseline_auroc(pos, neg):
    def cm(recs):
        return np.array([[len(r["diag"]), len(r["drug"]), len(r["proc"]), len(r["lab"])] for r in recs], float)
    X = np.r_[cm(pos), cm(neg)]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    lr = LogisticRegression(max_iter=1000).fit(X, y)
    return float(roc_auc_score(y, lr.predict_proba(X)[:, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default=os.path.join(OUTDIR, "g3_ar_ckpt.pt"))
    ap.add_argument("--train_visits", type=int, default=12000)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--n_gen", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    print(f"device={device}", flush=True)

    ck = torch.load(args.ckpt, map_location=device)
    gpt = GPT(**ck["cfg"]).to(device); gpt.load_state_dict(ck["model"]); gpt.eval()

    real_tr = [r for r in load_visit_codes("train", args.train_visits, rng) if r["drug"]]
    real_te = [r for r in load_visit_codes("test", 3000, rng) if r["drug"]]
    print(f"real train={len(real_tr)} test={len(real_te)}  [{time.time()-t0:.0f}s]", flush=True)

    gen = generate(gpt, None, args.n_gen, device, gamma=0.0, bs=1024)
    print(f"generated={len(gen)}  [{time.time()-t0:.0f}s]", flush=True)

    drug_codiag, band, band_drugs = build_indication_resources(real_tr)

    # negatives
    fine_tr = make_fine_corrupted(real_tr, drug_codiag, band, band_drugs, rng)
    fine_te = make_fine_corrupted(real_te, drug_codiag, band, band_drugs, rng)
    whole_tr = [corrupt(r, real_tr[rng.randrange(len(real_tr))], rng.choice(MODS)) for r in real_tr]
    whole_te = [corrupt(r, real_te[rng.randrange(len(real_te))], rng.choice(MODS)) for r in real_te]

    # balance training size
    k = min(len(real_tr), len(fine_tr), len(whole_tr))
    print(f"training C_fine + C_whole on N={k}/side ...", flush=True)
    C_fine = train_disc(real_tr[:k], fine_tr[:k], device, args.epochs, 256, seed=1, tag="C_fine", t0=t0)
    C_whole = train_disc(real_tr[:k], whole_tr[:k], device, args.epochs, 256, seed=2, tag="C_whole", t0=t0)

    res = {
        "C_fine_indication": {
            "auroc_real_vs_fineCorrupt": round(auroc(C_fine, real_te, fine_te, device), 4),
            "auroc_real_vs_generated(headroom)": round(auroc(C_fine, real_te, gen, device), 4),
            "count_baseline_auroc": round(count_baseline_auroc(real_te, fine_te), 4),
            "mean_real": round(float(score(C_fine, real_te, device).mean()), 4),
            "mean_fineCorrupt": round(float(score(C_fine, fine_te, device).mean()), 4),
            "mean_generated": round(float(score(C_fine, gen, device).mean()), 4),
        },
        "C_whole_reference": {
            "auroc_real_vs_wholeCorrupt": round(auroc(C_whole, real_te, whole_te, device), 4),
            "auroc_real_vs_fineCorrupt(blunt?)": round(auroc(C_whole, real_te, fine_te, device), 4),
            "auroc_real_vs_generated(headroom)": round(auroc(C_whole, real_te, gen, device), 4),
        },
        "n_train_per_side": k, "n_test": len(real_te), "n_gen": len(gen),
        "runtime_s": round(time.time() - t0, 1),
    }
    print("\n===== G4 FINE-GRAINED INDICATION CRITIC =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g4_finegrained.json"), "w"), indent=2)

    f = res["C_fine_indication"]; w = res["C_whole_reference"]
    print("\n--- reads ---", flush=True)
    print(f"single-code sensitivity: C_fine {f['auroc_real_vs_fineCorrupt']} vs C_whole(blunt) "
          f"{w['auroc_real_vs_fineCorrupt(blunt?)']}  (G1 whole critic was blunt here)", flush=True)
    print(f"headroom on generated:   C_fine {f['auroc_real_vs_generated(headroom)']} vs "
          f"C_whole {w['auroc_real_vs_generated(headroom)']} (whole was ~0.56)", flush=True)
    print(f"count-baseline (fine):   {f['count_baseline_auroc']} (expect ~0.5 = density-neutral)", flush=True)


if __name__ == "__main__":
    main()
