"""
MIMIC-III -> per-patient 4-modality visit sequences, for the PUBLISHED PromptEHR
baseline (AAAI-27 coherence work). Env-agnostic (pandas only); run in llmdt or phr2.

Modalities (match our MIMIC-IV critic structure diag/drug/proc/lab):
  diag : DIAGNOSES_ICD  -> 3-digit ICD9
  prod : PROCEDURES_ICD -> ICD9 procedure (capped)        [PromptEHR calls procedures 'prod']
  med  : PRESCRIPTIONS  -> FORMULARY_DRUG_CD (fallback DRUG)
  lab  : LABEVENTS      -> ITEMID of ABNORMAL-flagged labs (discrete, clinically meaningful)
Conditioning features (PromptEHR requires >=1): age at admission [num], gender [cat,2].

Each visit = one admission (HADM_ID), ordered by ADMITTIME. Per-modality vocab capped
to top-K by frequency -> contiguous indices. Output cache (pickle):
  {'patients':[{'subject_id','age','gender','visits':[{mod:[idx,...]},...]}],
   'vocab':{mod:{'code2idx','idx2code'}}, 'order':[...], 'cap':{...}}

Run:
  python aaai/code/promptehr_mimic3_build.py
"""
import os, pickle, time, argparse
from _env import ROOT
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

MIMIC = os.environ.get("MIMIC_III_DIR", "PATH/TO/mimic-iii-clinical-database-1.4")
OUT = os.path.join(ROOT, "promptehr_mimic3_cache.pkl")
ORDER = ["diag", "prod", "med", "lab"]
CAP = {"diag": 1000, "prod": 500, "med": 1000, "lab": 500}   # per-modality vocab caps


def f(name):
    return os.path.join(MIMIC, name)


def to_3digit_icd9(code):
    code = str(code)
    if code in ("", "nan"):
        return None
    if code.startswith("E"):
        return code[:4]
    return code[:3]


def build_vocab(counter, cap):
    keep = [c for c, _ in counter.most_common(cap)]
    code2idx = {c: i for i, c in enumerate(keep)}
    idx2code = {i: c for c, i in code2idx.items()}
    return {"code2idx": code2idx, "idx2code": idx2code}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic", default=MIMIC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--lab_chunk", type=int, default=2_000_000)
    args = ap.parse_args()
    t0 = time.time()
    g = lambda n: os.path.join(args.mimic, n)

    # ---- demographics ----
    print("[1] patients/admissions ...", flush=True)
    pat = pd.read_csv(g("PATIENTS.csv.gz"), usecols=["SUBJECT_ID", "GENDER", "DOB"])
    pat["DOB"] = pd.to_datetime(pat["DOB"], errors="coerce")
    gender = dict(zip(pat.SUBJECT_ID, (pat.GENDER == "F").astype(int)))   # M=0, F=1
    dob = dict(zip(pat.SUBJECT_ID, pat.DOB))

    adm = pd.read_csv(g("ADMISSIONS.csv.gz"), usecols=["SUBJECT_ID", "HADM_ID", "ADMITTIME"])
    adm["ADMITTIME"] = pd.to_datetime(adm["ADMITTIME"], errors="coerce")
    adm = adm.dropna(subset=["ADMITTIME"]).sort_values(["SUBJECT_ID", "ADMITTIME"])
    hadm_order = adm[["SUBJECT_ID", "HADM_ID", "ADMITTIME"]].copy()
    # age at admission (MIMIC shifts age>89 to ~300 -> clip)
    age = {}
    for sid, hid, at in hadm_order.itertuples(index=False):
        d = dob.get(sid)
        if pd.isnull(d) or pd.isnull(at):
            age[hid] = np.nan; continue
        a = at.year - d.year          # year-diff: overflow-safe vs MIMIC's ~300yr DOB shift
        if a > 89:
            a = 90.0                  # MIMIC shifts age>89 elderly -> clip
        elif a < 0:
            a = np.nan
        age[hid] = float(a)
    print(f"    {len(gender)} patients, {len(hadm_order)} admissions  [{time.time()-t0:.0f}s]", flush=True)

    # ---- per-modality codes per HADM ----
    visit_codes = defaultdict(lambda: {m: set() for m in ORDER})   # hadm -> {mod:set(codes)}
    cnt = {m: Counter() for m in ORDER}

    print("[2] diagnoses (3-digit ICD9) ...", flush=True)
    dx = pd.read_csv(g("DIAGNOSES_ICD.csv.gz"), usecols=["HADM_ID", "ICD9_CODE"], dtype={"ICD9_CODE": str})
    for hid, code in dx.itertuples(index=False):
        c = to_3digit_icd9(code)
        if c:
            visit_codes[hid]["diag"].add("D_" + c); cnt["diag"]["D_" + c] += 1

    print("[3] procedures (ICD9) ...", flush=True)
    pr = pd.read_csv(g("PROCEDURES_ICD.csv.gz"), usecols=["HADM_ID", "ICD9_CODE"], dtype={"ICD9_CODE": str})
    for hid, code in pr.itertuples(index=False):
        c = str(code)
        if c and c != "nan":
            visit_codes[hid]["prod"].add("P_" + c); cnt["prod"]["P_" + c] += 1

    print("[4] prescriptions (FORMULARY_DRUG_CD) ...", flush=True)
    rx = pd.read_csv(g("PRESCRIPTIONS.csv.gz"), usecols=["HADM_ID", "FORMULARY_DRUG_CD", "DRUG"],
                     dtype={"FORMULARY_DRUG_CD": str, "DRUG": str})
    for hid, fcd, drug in rx.itertuples(index=False):
        c = fcd if (isinstance(fcd, str) and fcd not in ("", "nan")) else drug
        if isinstance(c, str) and c not in ("", "nan") and pd.notnull(hid):
            visit_codes[hid]["med"].add("M_" + c); cnt["med"]["M_" + c] += 1

    print("[5] labevents (abnormal ITEMID, chunked) ...", flush=True)
    n_lab = 0
    for ch in pd.read_csv(g("LABEVENTS.csv.gz"), usecols=["HADM_ID", "ITEMID", "FLAG"],
                          chunksize=args.lab_chunk):
        ch = ch[(ch.FLAG == "abnormal") & ch.HADM_ID.notnull()]
        for hid, item in zip(ch.HADM_ID.astype(int), ch.ITEMID.astype(int)):
            visit_codes[hid]["lab"].add("L_" + str(item)); cnt["lab"]["L_" + str(item)] += 1
            n_lab += 1
    print(f"    abnormal lab events kept: {n_lab}  [{time.time()-t0:.0f}s]", flush=True)

    # ---- vocab (capped) ----
    vocab = {m: build_vocab(cnt[m], CAP[m]) for m in ORDER}
    for m in ORDER:
        print(f"    vocab[{m}] = {len(vocab[m]['code2idx'])} (of {len(cnt[m])} unique)", flush=True)

    # ---- assemble patients ----
    print("[6] assemble patient visit-sequences ...", flush=True)
    patients = []
    for sid, grp in hadm_order.groupby("SUBJECT_ID", sort=False):
        visits = []
        for hid in grp.HADM_ID:
            vc = visit_codes.get(hid)
            if vc is None:
                continue
            visit = {}
            nonempty = 0
            for m in ORDER:
                idxs = sorted({vocab[m]["code2idx"][c] for c in vc[m] if c in vocab[m]["code2idx"]})
                visit[m] = idxs
                nonempty += len(idxs)
            if nonempty > 0:
                visit["_age"] = float(age.get(hid, np.nan))
                visits.append(visit)
        if visits:
            ages = [v["_age"] for v in visits if np.isfinite(v["_age"])]
            patients.append({"subject_id": int(sid),
                             "gender": int(gender.get(sid, 0)),
                             "age": float(np.nanmean(ages)) if ages else 65.0,
                             "visits": [{m: v[m] for m in ORDER} for v in visits]})

    nv = sum(len(p["visits"]) for p in patients)
    multi = sum(len(p["visits"]) > 1 for p in patients)
    print(f"    patients={len(patients)} visits={nv} (multi-visit patients={multi})  [{time.time()-t0:.0f}s]", flush=True)

    out = {"patients": patients, "vocab": vocab, "order": ORDER, "cap": CAP,
           "stats": {"n_patients": len(patients), "n_visits": nv, "multi_visit": multi}}
    with open(args.out, "wb") as fo:
        pickle.dump(out, fo)
    print(f"[done] saved {args.out}  [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
