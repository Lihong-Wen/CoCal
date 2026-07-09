"""
G1 gate — endogenous cross-modal clinical-consistency critic (go/no-go).

Premise of direction B: a learned, endogenous critic can tell a clinically
coherent record (real) from one whose modalities are individually plausible but
jointly incoherent (corrupted-real). If it can't, B's whole premise dies cheaply
here — before any generator / reverse sampler is built.

Tests:
  (main) real vs corrupted-real AUROC on held-out visits.
  (control 1) count-only baseline AUROC — must be ~0.5, else corruption leaks counts.
  (control 2) per-modality AUROC — which modality carries the coherence signal.
  (gate b) injected impossible diag-drug combos (zero co-occurrence, each frequent)
           must score LOWER than clean real.

CPU by default. No generator, no reverse sampler. Reuses the existing
MedDiTPro MIMIC-IV pkls.
"""
import pickle, json, random, argparse, time
import os
from _env import ROOT
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DATA = os.path.join(ROOT, "data", "mimic4")
OUT  = os.path.join(ROOT, "g1_results.json")
VOCAB = 4598
RANGES = {"diag": (17, 1154), "drug": (1155, 2952), "proc": (2953, 3701), "lab": (3702, 4597)}
MODS = ["diag", "drug", "proc", "lab"]


def load_visits(split, max_visits, rng):
    """Return list of dicts {mod: sorted list of real code ids}. One per visit."""
    d = pickle.load(open(f"{DATA}\\mimic_iv_icd9_{split}_ehr.pkl", "rb"))
    visits = []
    for pid, p in d.items():
        for vid in p["visit_order"]:
            v = p["visits"][vid]
            rec = {}
            for m in MODS:
                lo, hi = RANGES[m]
                rec[m] = [c for c in (v.get(f"{m}_code", []) or []) if lo <= c <= hi]
            # need cross-modal structure: >=2 non-empty modalities and diag present
            nonempty = sum(1 for m in MODS if rec[m])
            if rec["diag"] and nonempty >= 2:
                visits.append(rec)
    rng.shuffle(visits)
    return visits[:max_visits]


def multihot(rec, x):
    """Write a record's codes into preallocated zero vector x (in place)."""
    for m in MODS:
        for c in rec[m]:
            x[c] = 1.0


def corrupt(rec, donor, mod):
    """Replace modality `mod` of rec with donor's same-modality codes."""
    out = {m: rec[m] for m in MODS}
    out[mod] = donor[mod]
    return out


def build_xy(visits, donors, rng, fixed_mod=None):
    """Each visit -> 1 real (y=1) + 1 corrupted (y=0). Returns code-index lists + y + counts."""
    recs, ys = [], []
    for rec in visits:
        recs.append(rec); ys.append(1)
        mod = fixed_mod or rng.choice(MODS)
        donor = donors[rng.randrange(len(donors))]
        recs.append(corrupt(rec, donor, mod)); ys.append(0)
    return recs, np.array(ys, dtype=np.float32)


def to_dense_batch(recs, idx, device):
    x = torch.zeros(len(idx), VOCAB, dtype=torch.float32)
    for bi, ri in enumerate(idx):
        multihot(recs[ri], x[bi])
    return x.to(device)


def counts_matrix(recs):
    M = np.zeros((len(recs), 4), dtype=np.float32)
    for i, r in enumerate(recs):
        M[i] = [len(r["diag"]), len(r["drug"]), len(r["proc"]), len(r["lab"])]
    return M


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(VOCAB, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


def score_recs(model, recs, device, bs=512):
    model.eval()
    out = np.zeros(len(recs), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(recs), bs):
            idx = list(range(s, min(s + bs, len(recs))))
            logit = model(to_dense_batch(recs, idx, device))
            out[idx] = torch.sigmoid(logit).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--train_visits", type=int, default=40000)
    ap.add_argument("--test_visits", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()

    print("loading visits...")
    tr = load_visits("train", args.train_visits, rng)
    te = load_visits("test", args.test_visits, rng)
    print(f"  train visits={len(tr)}  test visits={len(te)}")

    # build train/test (real + random-modality corruption)
    tr_recs, tr_y = build_xy(tr, tr, rng)
    te_recs, te_y = build_xy(te, te, rng)
    print(f"  train ex={len(tr_recs)}  test ex={len(te_recs)}")

    model = Critic().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    order = list(range(len(tr_recs)))
    y_t = torch.tensor(tr_y)
    for ep in range(args.epochs):
        model.train(); rng.shuffle(order); tot = 0.0
        for s in range(0, len(order), args.bs):
            idx = order[s:s + args.bs]
            xb = to_dense_batch(tr_recs, idx, device)
            yb = y_t[idx].to(device)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        print(f"  epoch {ep+1}/{args.epochs} loss={tot/len(order):.4f}  [{time.time()-t0:.0f}s]")

    # ---- main AUROC ----
    te_scores = score_recs(model, te_recs, device)
    main_auroc = roc_auc_score(te_y, te_scores)

    # ---- control 1: count-only baseline ----
    Xtr_c, Xte_c = counts_matrix(tr_recs), counts_matrix(te_recs)
    lr = LogisticRegression(max_iter=1000).fit(Xtr_c, tr_y)
    count_auroc = roc_auc_score(te_y, lr.predict_proba(Xte_c)[:, 1])

    # ---- control 2: per-modality AUROC ----
    permod = {}
    for m in MODS:
        recs_m, y_m = build_xy(te, te, rng, fixed_mod=m)
        sc = score_recs(model, recs_m, device)
        permod[m] = float(roc_auc_score(y_m, sc))

    # ---- gate b: injected impossible diag-drug combos ----
    # co-occurrence over TRAIN visits; pick frequent diag a and frequent drug b w/ zero co-occ.
    diag_freq, drug_freq = defaultdict(int), defaultdict(int)
    cooc = defaultdict(set)  # diag -> set of drugs seen together
    for rec in tr:
        ds, ms = set(rec["diag"]), set(rec["drug"])
        for a in ds: diag_freq[a] += 1
        for b in ms: drug_freq[b] += 1
        for a in ds:
            cooc[a] |= ms
    # candidates = individually FREQUENT codes (appear in >=1% of visits), so each
    # injected code is "plausible"; we then find pairs that NEVER co-occur -> a
    # statistically-impossible cross-modal combo of two common codes.
    thr = max(20, int(0.01 * len(tr)))
    diag_cand = sorted([a for a, f in diag_freq.items() if f >= thr], key=lambda a: -diag_freq[a])[:150]
    drug_cand = sorted([b for b, f in drug_freq.items() if f >= thr], key=lambda b: -drug_freq[b])[:150]
    impossible = []  # (a_diag, b_drug) each frequent, never co-occur
    for a in diag_cand:
        for b in drug_cand:
            if b not in cooc[a]:
                impossible.append((a, b)); break
        if len(impossible) >= 30:
            break

    clean_recs, inj_recs = [], []
    for a, b in impossible:
        # real test visits containing diag a but not drug b
        cands = [r for r in te if a in r["diag"] and b not in r["drug"]]
        rng.shuffle(cands)
        for r in cands[:20]:
            clean_recs.append(r)
            r2 = {m: list(r[m]) for m in MODS}; r2["drug"] = r2["drug"] + [b]
            inj_recs.append(r2)
    if clean_recs:
        cs = score_recs(model, clean_recs, device)
        isc = score_recs(model, inj_recs, device)
        inj_drop = float(cs.mean() - isc.mean())
        inj_flag = float((isc < 0.5).mean())
        inj_clean_mean, inj_inj_mean = float(cs.mean()), float(isc.mean())
        n_inj = len(clean_recs)
    else:
        inj_drop = inj_flag = inj_clean_mean = inj_inj_mean = float("nan"); n_inj = 0

    verdict = (main_auroc >= 0.80) and (main_auroc - count_auroc >= 0.10) and (inj_drop > 0)
    res = {
        "main_auroc_real_vs_corrupted": round(main_auroc, 4),
        "count_baseline_auroc": round(count_auroc, 4),
        "critic_minus_count": round(main_auroc - count_auroc, 4),
        "per_modality_auroc": {k: round(v, 4) for k, v in permod.items()},
        "injected_contradiction": {
            "n_pairs": len(impossible), "n_records": n_inj,
            "clean_mean_score": round(inj_clean_mean, 4),
            "injected_mean_score": round(inj_inj_mean, 4),
            "score_drop": round(inj_drop, 4),
            "flag_rate_below_0.5": round(inj_flag, 4),
        },
        "config": {"train_visits": len(tr), "test_visits": len(te),
                   "epochs": args.epochs, "seed": args.seed, "device": args.device},
        "G1_PASS": bool(verdict),
        "runtime_s": round(time.time() - t0, 1),
    }
    print("\n===== G1 RESULTS =====")
    print(json.dumps(res, indent=2))
    json.dump(res, open(OUT, "w"), indent=2)
    print(f"\nsaved -> {OUT}")
    print("VERDICT:", "PASS (premise holds, proceed to sampler/G2)" if verdict
          else "FAIL (critic can't see incoherence — reconsider before GPU)")


if __name__ == "__main__":
    main()
