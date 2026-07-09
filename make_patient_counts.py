"""Emit per-patient record-count JSONs (in real_test order) for the 3 published models,
so `standard_metrics.py --patient_counts <json>` can do a patient-level R_cal/R_eval split
(cal != test). Self-contained; each model's boundaries are recovered from its own source:
  HALO       : testDataset.pkl is a patient list -> visit counts.
  PromptEHR  : replay the seed-42 patient shuffle+split on promptehr_mimic3_cache.pkl.
  MSIC       : data_seed unknown -> seed-independent patient-block matching vs the raw records.
All three reproduce the sealed OLD numbers when the resulting counts are NOT used
(i.e. running standard_metrics without --patient_counts stays cal=test)."""
import os, pickle, json, random
from _env import ROOT
from collections import defaultdict

AAAI = ROOT
SEED = 42


def counts_halo(pkl_real):
    testds = pickle.load(open(os.path.join(AAAI, "code", "HALO_Inpatient", "data", "testDataset.pkl"), "rb"))
    return [len(p["visits"]) for p in testds]   # flatten() kept every visit (sum == real_test)


def counts_promptehr(pkl_real):
    cache = pickle.load(open(os.path.join(AAAI, "promptehr_mimic3_cache.pkl"), "rb"))
    pats = cache["patients"]; random.Random(SEED).shuffle(pats)
    n = len(pats); ntr, nva = int(n * 0.8), int(n * 0.1); te = pats[ntr + nva:]
    ORD = ["diag", "prod", "med", "lab"]
    return [sum(1 for v in p["visits"] if sum(len(v[m]) for m in ORD) > 0) for p in te]


def counts_msic(pkl_real):
    import dill
    ORD = ["sym", "diag", "med"]
    def flat(pats):
        r = []
        for p in pats:
            for visit in p:
                adm = visit[0]; rec = {ORD[k]: sorted({int(c) for c in adm[k]}) for k in range(3)}
                if sum(len(rec[m]) for m in ORD) > 0: r.append(rec)
        return r
    def rk(rec): return tuple((m, tuple(rec[m])) for m in ORD)
    data = dill.load(open(os.path.join(AAAI, "code", "MSIC", "data", "records_final_mimic3.pkl"), "rb"))
    data = [i for i in data if len(i) <= 5]
    byfirst = defaultdict(list)
    for p in data:
        b = flat([p])
        if b: byfirst[rk(b[0])].append([rk(r) for r in b])
    for k in byfirst: byfirst[k].sort(key=len, reverse=True)
    prk = [rk(r) for r in pkl_real]
    counts, pos, fb = [], 0, 0
    while pos < len(prk):
        m = None
        for b in byfirst.get(prk[pos], []):
            if prk[pos:pos + len(b)] == b: m = b; break
        if m is None: counts.append(1); pos += 1; fb += 1
        else: counts.append(len(m)); pos += len(m)
    if fb: print(f"  [msic] WARNING {fb} block-match fallbacks", flush=True)
    return counts


JOBS = [
    ("halo_mimic3_records.pkl", counts_halo),
    ("promptehr_mimic3_records.pkl", counts_promptehr),
    ("msic_mimic3_records_ho.pkl", counts_msic),
]

if __name__ == "__main__":
    for rec, fn in JOBS:
        d = pickle.load(open(os.path.join(AAAI, rec), "rb"))
        counts = fn(d["real"])
        assert sum(counts) == len(d["real"]), (rec, sum(counts), len(d["real"]))
        out = os.path.join(AAAI, rec.replace(".pkl", "_patient_counts.json"))
        json.dump(counts, open(out, "w"))
        print(f"{rec}: patients={len(counts)} records={sum(counts)} -> {os.path.basename(out)}", flush=True)
