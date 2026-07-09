"""
G12 — clinical-validity of the endogenous critic (the necessary-not-sufficient
check the user flagged): does the critic measure CLINICAL coherence, or just
arbitrary statistical structure?

Non-circular test: an EXTERNAL curated drug->indication table (clinical
pharmacology, NOT derived from the data; the critic never saw it). Construct
count-neutral perturbations of real records:
  - CONTRADICTORY: replace k drugs with curated drugs whose indication diagnoses
    are ALL ABSENT (e.g. insulin without diabetes) -> clinically implausible.
  - CONTROL: replace k drugs with curated drugs whose indication IS present ->
    clinically consistent (matched perturbation, isolates "contradiction" from
    "any replacement").
If the critic (trained endogenously on real-vs-corrupted, no drug-indication
knowledge) scores CONTRADICTORY << CONTROL with a monotone dose-response in k,
it independently rediscovered clinical drug-indication structure => clinically
meaningful.
"""
import os, sys, json, time, random, argparse, pickle
from _env import ROOT
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import load_visit_codes, MODS, RANGES, VOCAB
from discriminator_control import train_disc, score, make_corrupted

DATA = os.path.join(ROOT, "data", "mimic4")
OUTDIR = ROOT

# EXTERNAL curated drug -> indication ICD-9 (3-char) — clinical pharmacology, not data.
INDICATION = {
    "M_INSULIN": ["250"], "M_GLAR": ["250"], "M_HUMU": ["250"],
    "M_FURO": ["428", "276", "585", "584", "401", "571"],
    "M_SPIR": ["428", "571", "401"], "M_HYDZ": ["401", "428"],
    "M_LISI": ["401", "403", "428", "250"], "M_AMLO": ["401", "403", "414"],
    "M_METO": ["401", "427", "414", "428", "412"], "M_TOPR": ["401", "427", "414", "428", "412"],
    "M_ATOR": ["272", "414", "412"], "M_SIMV": ["272", "414", "412"],
    "M_IPRA": ["496", "493", "518"], "M_TIOT": ["496", "493"],
    "M_PANT": ["530"], "M_OMEP": ["530"],
    "M_TRAZ": ["311", "327", "300"], "M_LORA": ["300", "327"],
    "M_FOLI": ["285", "281"], "M_VANC": ["041", "038"], "M_CEFA": ["041", "599"],
    "M_NICO": ["305"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--critic_train", type=int, default=12000)
    ap.add_argument("--critic_epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    print(f"device={device}", flush=True)

    c2i = pickle.load(open(DATA + r"\mimic_iv_icd9_code_to_index.pkl", "rb"))
    drug_ind = {}                              # drug_id -> set of indication diag ids
    for dname, inds in INDICATION.items():
        if dname not in c2i:
            continue
        ids = {c2i["D_" + p] for p in inds if ("D_" + p) in c2i}
        if ids:
            drug_ind[c2i[dname]] = ids
    print(f"curated drugs usable: {len(drug_ind)} / {len(INDICATION)}  [{time.time()-t0:.0f}s]", flush=True)

    pool = load_visit_codes("train", 40000, rng)
    test = [r for r in load_visit_codes("test", 4000, rng) if len(r["drug"]) >= 2]
    crit = train_disc(pool[:args.critic_train], make_corrupted(pool[:args.critic_train], rng),
                      device, args.critic_epochs, 256, seed=1, tag="critic", t0=t0)
    print(f"critic trained; test records={len(test)}  [{time.time()-t0:.0f}s]", flush=True)

    drug_ids = list(drug_ind.keys())

    def perturb(rec, k, mode):
        """replace k drugs with curated drugs that are CONTRADICTORY or CONTROL."""
        Dg = set(rec["diag"]); have = set(rec["drug"])
        cands = []
        for d in drug_ids:
            if d in have:
                continue
            hit = len(drug_ind[d] & Dg) > 0
            if (mode == "control" and hit) or (mode == "contradict" and not hit):
                cands.append(d)
        if len(cands) < k or len(rec["drug"]) < k:
            return None
        rng.shuffle(cands)
        rep = cands[:k]
        keep = list(rec["drug"]); rng.shuffle(keep); keep = keep[k:]   # drop k random
        out = {m: list(rec[m]) for m in MODS}
        out["drug"] = keep + rep
        return out

    # build variant cohorts
    KS = [1, 2, 3]
    cohorts = {"clean": [], "contradict": {k: [] for k in KS}, "control": {k: [] for k in KS}}
    for r in test:
        # only use records that admit both a contradiction AND a control at k=3 (paired)
        ok = True
        built = {}
        for mode in ["contradict", "control"]:
            for k in KS:
                v = perturb(r, k, mode)
                if v is None:
                    ok = False
                built[(mode, k)] = v
        if not ok:
            continue
        cohorts["clean"].append({m: list(r[m]) for m in MODS})
        for mode in ["contradict", "control"]:
            for k in KS:
                cohorts[mode][k].append(built[(mode, k)])

    n = len(cohorts["clean"])
    print(f"paired test cohort n={n}  [{time.time()-t0:.0f}s]", flush=True)
    sc_clean = score(crit, cohorts["clean"], device)
    res = {"n": n, "clean": round(float(sc_clean.mean()), 4),
           "contradict": {}, "control": {}}
    per = {"clean": sc_clean}                       # per-record scores for scatter/strip plots
    for k in KS:
        sc_con = score(crit, cohorts["contradict"][k], device)
        sc_ctl = score(crit, cohorts["control"][k], device)
        res["contradict"][k] = round(float(sc_con.mean()), 4)
        res["control"][k] = round(float(sc_ctl.mean()), 4)
        per[f"contradict_{k}"] = sc_con
        per[f"control_{k}"] = sc_ctl
    np.savez(os.path.join(OUTDIR, "figs", "_g12_per_record.npz"), **per)
    print(f"saved per-record scores -> figs/_g12_per_record.npz  [{time.time()-t0:.0f}s]", flush=True)

    print("\n===== G12 CLINICAL VALIDITY =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g12_clinical_validity.json"), "w"), indent=2)

    cl = res["clean"]; con = res["contradict"]; ctl = res["control"]
    mono = con[1] > con[2] > con[3]
    gap = ctl[3] - con[3]
    print(f"\nclean={cl}", flush=True)
    print(f"contradict k=1/2/3: {con[1]}/{con[2]}/{con[3]}  (monotone down: {mono})", flush=True)
    print(f"control   k=1/2/3: {ctl[1]}/{ctl[2]}/{ctl[3]}", flush=True)
    print(f"contradict-vs-control gap @k=3: {gap:+.4f}", flush=True)
    verdict = mono and gap > 0.03 and con[3] < cl
    print("VERDICT:", "PASS — critic detects external clinical contradictions it never trained on (clinically meaningful)"
          if verdict else "WEAK/FAIL — critic does not cleanly track external clinical contradictions", flush=True)


if __name__ == "__main__":
    main()
