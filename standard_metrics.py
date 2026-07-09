"""
Standard metric table (fidelity / utility / privacy) across 3 cohort-selection
variants, all at the SAME budget M (isolates the SELECTION strategy):
  - Raw            : random-M subset (generator output, no coherence selection)
  - Top-K critic   : top-M by ensemble critic score (naive / Coogee-style post-hoc filter)
  - Ours dist-match: ensemble + hard distribution matching (g14)

Answers the reviewer question: does improving cross-modal coherence cost traditional
fidelity, downstream utility, or privacy?

Columns:
  cohere/gap : critic-B score of cohort (higher=more real-like) + gap = real - cohort
  Uni_R2     : dimension-wise code-prevalence R^2 (real_test vs cohort)
  Bi_R2      : pairwise co-occurrence R^2 among top-200 frequent codes
  TSTR       : generic train-on-synth/test-on-real, predict each frequent code from the
               REST (AUROC), mean over targets; 'Real(TRTR)' = train-on-real upper bound
  xmTSTR     : CROSS-MODAL utility -- predict each frequent <target_mod> (default med)
               code using ONLY the OTHER modalities as features (probes dx/lab->med
               coherence directly). AUROC/AUPRC/F1 mean over target-mod codes.
  DCR        : near-duplication check -- median nearest-neighbour Jaccard DISTANCE from
               cohort to real_train (+5th pct). Compare to the holdout baseline
               (R_eval->train): cohort DCR >= holdout DCR => synth is no closer to the
               training set than genuine held-out records, i.e. NO EVIDENCE of near-
               duplication in this check. This is a sanity check, NOT a privacy guarantee.

Run in llmdt (critics on GPU if available; sklearn/numpy on CPU):
  python aaai/code/standard_metrics.py --rec aaai/promptehr_mimic3_records.pkl --name PromptEHR --select 1000
  python aaai/code/standard_metrics.py --rec aaai/msic_mimic3_records_ho.pkl --name MSIC_heldout --select 375
"""
import os, sys, json, pickle, argparse, random
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from scipy.stats import ks_2samp, wasserstein_distance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_pipeline import train_critic, cscore, _corrupt, _mh_matrix, prevalence, pairwise_jaccard
from promptehr_mimic3_eval import offsetter, offset_recs, ens_score, dist_match_select


def unigram_r2(real_prev, recs, mods, vocab):
    p = prevalence(recs, mods, vocab)
    return 0.0 if np.std(p) < 1e-9 else float(np.corrcoef(real_prev, p)[0, 1] ** 2)


def bigram_r2(Xreal, recs, mods, vocab, topn=200):
    Xc = _mh_matrix(recs, mods, vocab).numpy()
    top = np.argsort(Xreal.mean(0))[::-1][:topn]          # may be < topn if vocab is small
    Cr = (Xreal[:, top].T @ Xreal[:, top]) / len(Xreal)
    Cc = (Xc[:, top].T @ Xc[:, top]) / len(Xc)
    iu = np.triu_indices(len(top), k=1)
    a, b = Cr[iu], Cc[iu]
    return 0.0 if a.std() < 1e-9 or b.std() < 1e-9 else float(np.corrcoef(a, b)[0, 1] ** 2)


def _fit_auc(Xtr, ytr, Xte, yte):
    clf = LogisticRegression(max_iter=150, solver="liblinear").fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    return roc_auc_score(yte, p), average_precision_score(yte, p), f1_score(yte, (p >= 0.5).astype(int), zero_division=0)


def tstr(Xtrain, Xtest, targets):
    """generic: predict each target code from the REST (mask target col)."""
    au, ap, f1 = [], [], []
    for t in targets:
        ytr, yte = Xtrain[:, t].copy(), Xtest[:, t].copy()
        if ytr.sum() < 5 or yte.sum() < 5 or ytr.sum() >= len(ytr) - 1:
            continue
        ctr, cte = Xtrain[:, t].copy(), Xtest[:, t].copy()
        Xtrain[:, t] = 0; Xtest[:, t] = 0
        try:
            a, p, f = _fit_auc(Xtrain, ytr, Xtest, yte)
            au.append(a); ap.append(p); f1.append(f)
        finally:
            Xtrain[:, t] = ctr; Xtest[:, t] = cte
    n = max(1, len(au))
    return round(np.sum(au)/n, 4), round(np.sum(ap)/n, 4), round(np.sum(f1)/n, 4)


def xmodal_tstr(Xtrain, Xtest, target_codes, feature_cols):
    """cross-modal: predict each target-modality code using ONLY other-modality features."""
    Ftr, Fte = Xtrain[:, feature_cols], Xtest[:, feature_cols]
    au, ap, f1 = [], [], []
    for t in target_codes:
        ytr, yte = Xtrain[:, t], Xtest[:, t]
        if ytr.sum() < 5 or yte.sum() < 5 or ytr.sum() >= len(ytr) - 1:
            continue
        a, p, f = _fit_auc(Ftr, ytr, Fte, yte)
        au.append(a); ap.append(p); f1.append(f)
    n = max(1, len(au))
    return round(np.sum(au)/n, 4), round(np.sum(ap)/n, 4), round(np.sum(f1)/n, 4)


def dcr(X, Xref):
    """median (+5th pct) nearest-neighbour Jaccard DISTANCE from each row of X to Xref."""
    Xr = Xref.astype(bool); rsum = Xr.sum(1)
    out = np.empty(len(X))
    for i, x in enumerate(X.astype(bool)):
        inter = (Xr & x).sum(1)
        out[i] = 1.0 - (inter / np.maximum(rsum + x.sum() - inter, 1)).max()
    return round(float(np.median(out)), 4), round(float(np.percentile(out, 5)), 4)


def modality_cols(order, vsz, target_mod):
    off = 0; tcols = []
    for m in order:
        if m == target_mod:
            tcols = list(range(off, off + vsz[m]))
        off += vsz[m]
    tset = set(tcols)
    return tcols, [c for c in range(off) if c not in tset]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--name", default="generator")
    ap.add_argument("--select", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topn", type=int, default=200)
    ap.add_argument("--ntargets", type=int, default=30)
    ap.add_argument("--target_mod", default="med", help="cross-modal prediction target modality")
    ap.add_argument("--dcr_ref", type=int, default=2000, help="#real_train reference records for DCR")
    ap.add_argument("--dcr_n", type=int, default=1500, help="#rows scored for DCR (cohort/holdout cap)")
    ap.add_argument("--patient_counts", default="", help="JSON list of per-patient record counts (real order); enables patient-level R_cal/R_eval split (cal!=test)")
    ap.add_argument("--cal_split_seed", type=int, default=2024, help="seed for the patient-level cal/eval split")
    args = ap.parse_args()
    rng = random.Random(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)

    d = pickle.load(open(args.rec, "rb"))
    order, vsz = d["order"], d["vocab_sizes"]
    offsets, VOCAB = offsetter(order, vsz); mods = order
    synth = offset_recs(d["synth"], order, offsets)
    real_test = offset_recs(d["real"], order, offsets)
    if d.get("real_train"):
        real_train = offset_recs(d["real_train"], order, offsets)
    else:
        rr = list(real_test); rng.shuffle(rr); h = len(rr) // 2
        real_train, real_test = rr[:h], rr[h:]
    M = args.select or min(len(real_test), len(synth), 1000)
    tmod = args.target_mod if args.target_mod in order else order[-1]
    tcols, fcols = modality_cols(order, vsz, tmod)
    print(f"[{args.name}] VOCAB={VOCAB} real_train={len(real_train)} real_test={len(real_test)} "
          f"synth={len(synth)} | M={M} | xmodal target='{tmod}' ({len(tcols)} codes)", flush=True)

    nq = max(1, len(real_train) // 4)
    ens = [train_critic(real_train[i*nq:(i+1)*nq], _corrupt(real_train[i*nq:(i+1)*nq], mods, rng),
                        mods, VOCAB, device, seed=10+i) for i in range(3)]
    critB = train_critic(real_train[3*nq:], _corrupt(real_train[3*nq:], mods, rng), mods, VOCAB, device, seed=99)
    # Patient-level calibration/eval split of the held-out real set (cal != test).
    # The patient-disjoint protocol is MANDATORY: without --patient_counts we refuse to
    # run rather than silently fall back to the (leaky) cal=test setting.
    if not args.patient_counts:
        raise ValueError(
            "--patient_counts is required for the patient-disjoint protocol "
            "(R_cal and R_test must not share patients). Generate it with make_patient_counts.py.")
    counts = json.load(open(args.patient_counts))
    assert sum(counts) == len(real_test), (sum(counts), len(real_test))
    rec_pat = np.repeat(np.arange(len(counts)), counts)
    pat_idx = list(range(len(counts))); random.Random(args.cal_split_seed).shuffle(pat_idx)
    cal_pats = set(pat_idx[:len(pat_idx) // 2])
    cal_mask = np.array([p in cal_pats for p in rec_pat])
    real_cal = [real_test[i] for i in range(len(real_test)) if cal_mask[i]]
    real_eval = [real_test[i] for i in range(len(real_test)) if not cal_mask[i]]
    print(f"  [cal!=test] patients={len(counts)} -> R_cal={len(real_cal)} R_eval={len(real_eval)}", flush=True)
    prev_cal = prevalence(real_cal, mods, VOCAB)                    # dist-match target marginal (from R_cal)
    real_ens = ens_score(ens, real_cal, mods, VOCAB, device)        # dist-match target score-dist (from R_cal)
    real_prev = prevalence(real_eval, mods, VOCAB)                  # evaluation prevalence (Uni-R2 / prev-r), from R_eval
    realB_scores = cscore(critB, real_eval, mods, VOCAB, device)    # eval critB score dist (KS/Wass ref), from R_eval
    critB_real = float(realB_scores.mean())
    sEns = ens_score(ens, synth, mods, VOCAB, device)

    idx = list(range(len(synth))); rng.shuffle(idx)
    cohorts = {"Raw (rand-M)": [synth[i] for i in idx[:M]],
               "Threshold 70% (Coogee)": [synth[i] for i in np.argsort(sEns)[::-1][:int(.70 * len(synth))]],
               "Top-K critic": [synth[i] for i in np.argsort(sEns)[::-1][:M]],
               "Ours dist-match": dist_match_select(synth, sEns, real_ens, prev_cal, M, mods, VOCAB)}

    Xtest = _mh_matrix(real_eval, mods, VOCAB).numpy()
    prev_tr = _mh_matrix(real_train, mods, VOCAB).numpy().mean(0)
    targets = [int(c) for c in np.argsort(prev_tr)[::-1] if 0.05 <= prev_tr[c] <= 0.8][:args.ntargets]
    tset = set(tcols)
    xtargets = [int(c) for c in np.argsort(prev_tr)[::-1] if c in tset and 0.05 <= prev_tr[c] <= 0.8][:args.ntargets]
    Xtrain_real = _mh_matrix(real_train[:5000], mods, VOCAB).numpy()

    # DCR reference (real_train subsample) + holdout baseline (real_test -> train)
    ref = [real_train[i] for i in rng.sample(range(len(real_train)), min(args.dcr_ref, len(real_train)))]
    Xref = _mh_matrix(ref, mods, VOCAB).numpy()
    hold = real_eval[:args.dcr_n]
    dcr_hold = dcr(_mh_matrix(hold, mods, VOCAB).numpy(), Xref)

    rows = {"Real (TRTR ref)": {"cohere": round(critB_real, 4), "gap": 0.0, "KS": 0.0, "Wass": 0.0,
                                "fid_prev": 1.0, "Uni_R2": 1.0, "Bi_R2": 1.0,
                                "TSTR": tstr(Xtrain_real, Xtest.copy(), targets),
                                "xmTSTR": xmodal_tstr(Xtrain_real, Xtest, xtargets, fcols),
                                "DCR": dcr_hold, "density": round(float(np.mean([sum(len(r[m]) for m in mods) for r in real_eval])), 1)}}
    for label, cohort in cohorts.items():
        Xc = _mh_matrix(cohort, mods, VOCAB).numpy()
        cs_arr = cscore(critB, cohort, mods, VOCAB, device)
        cs = float(cs_arr.mean())
        rows[label] = {"cohere": round(cs, 4), "gap": round(critB_real - cs, 4),
                       "KS": round(float(ks_2samp(cs_arr, realB_scores).statistic), 4),
                       "Wass": round(float(wasserstein_distance(cs_arr, realB_scores)), 4),
                       "fid_prev": round(float(np.corrcoef(real_prev, prevalence(cohort, mods, VOCAB))[0, 1]), 4),
                       "Uni_R2": round(unigram_r2(real_prev, cohort, mods, VOCAB), 4),
                       "Bi_R2": round(bigram_r2(Xtest, cohort, mods, VOCAB, args.topn), 4),
                       "TSTR": tstr(Xc.copy(), Xtest.copy(), targets),
                       "xmTSTR": xmodal_tstr(Xc, Xtest, xtargets, fcols),
                       "DCR": dcr(Xc[:args.dcr_n], Xref),
                       "density": round(float(np.mean([sum(len(r[m]) for m in mods) for r in cohort])), 1)}

    hdr = f"{'cohort':<18}{'cohere':>7}{'gap':>7}{'Uni':>7}{'Bi':>7}{'TSTR':>7}{'xmTSTR':>8}{'xmF1':>7}{'DCR':>7}{'dens':>7}"
    print("\n" + hdr); print("-" * len(hdr))
    for k, v in rows.items():
        print(f"{k:<18}{v['cohere']:>7}{v['gap']:>7}{v['Uni_R2']:>7}{v['Bi_R2']:>7}{v['TSTR'][0]:>7}"
              f"{v['xmTSTR'][0]:>8}{v['xmTSTR'][2]:>7}{v['DCR'][0]:>7}{v['density']:>7}")
    print(f"\nDCR check: holdout(R_eval->train) median={dcr_hold[0]} (p5={dcr_hold[1]}). "
          f"cohort DCR >= holdout => no evidence of near-duplication (sanity check, not a privacy guarantee).", flush=True)

    out = {"name": args.name, "M": M, "critB_real": round(critB_real, 4),
           "n_targets": len(targets), "n_xtargets": len(xtargets), "target_mod": tmod,
           "dcr_holdout": dcr_hold, "rows": rows, "vocab": VOCAB}
    outp = args.rec.replace(".pkl", "_stdmetrics.json")
    json.dump(out, open(outp, "w"), indent=2)
    print(f"saved {outp}", flush=True)


if __name__ == "__main__":
    main()
