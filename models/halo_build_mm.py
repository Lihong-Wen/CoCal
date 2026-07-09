"""
Build a MULTIMODAL HALO dataset from the parsed MIMIC-III cache, so HALO (which is
vocabulary-agnostic) becomes a cross-modal coherence baseline with the SAME 4
modalities + vocab as PromptEHR (diag/prod/med/lab, combined vocab 2790).

Reuses aaai/promptehr_mimic3_cache.pkl (patients -> visits -> {diag,prod,med,lab}
local-index lists). Each HALO visit = union of the visit's codes shifted into a
combined vocab by per-modality offsets (IDENTICAL offsets to the eval's offsetter,
so generated codes decode straight back to per-modality records).

Output (HALO expects ./data/ relative to its repo root):
  ./data/{train,val,test}Dataset.pkl = list of {'visits': [[combined code ids]], 'labels': zeros(25)}
  ./data/{codeToIndex,indexToCode,idToLabel}.pkl  (identity maps; decoding is by offset range)
Then edit config.py code_vocab_size=<VOCAB>, total_vocab_size=<VOCAB>+25+3.
Run with cwd = HALO_Inpatient:  python halo_build_mm.py
"""
import os, pickle, numpy as np
from sklearn.model_selection import train_test_split

CACHE = r"<COCAL_ROOT>\promptehr_mimic3_cache.pkl"
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ORDER = ["diag", "prod", "med", "lab"]
LABELS = 25
MAXV = 45                      # n_ctx=48 -> positions 2..47 for visits/end/pad; cap visits

d = pickle.load(open(CACHE, "rb"))
pats, vocab = d["patients"], d["vocab"]
sizes = {m: len(vocab[m]["code2idx"]) for m in ORDER}
off, OFFSETS = 0, {}
for m in ORDER:
    OFFSETS[m] = off; off += sizes[m]
VOCAB = off
print(f"modality sizes={sizes} offsets={OFFSETS} VOCAB={VOCAB}")

halo = []
for p in pats:
    visits = []
    for v in p["visits"][:MAXV]:
        codes = []
        for m in ORDER:
            o = OFFSETS[m]
            codes += [int(c) + o for c in v[m]]
        codes = sorted(set(codes))
        if codes:
            visits.append(codes)
    if visits:
        halo.append({"visits": visits, "labels": np.zeros(LABELS)})

train, test = train_test_split(halo, test_size=0.2, random_state=4, shuffle=True)
train, val = train_test_split(train, test_size=0.1, random_state=4, shuffle=True)
os.makedirs(OUTDIR, exist_ok=True)
pickle.dump(train, open(os.path.join(OUTDIR, "trainDataset.pkl"), "wb"))
pickle.dump(val, open(os.path.join(OUTDIR, "valDataset.pkl"), "wb"))
pickle.dump(test, open(os.path.join(OUTDIR, "testDataset.pkl"), "wb"))
pickle.dump({i: i for i in range(VOCAB)}, open(os.path.join(OUTDIR, "codeToIndex.pkl"), "wb"))
pickle.dump({i: str(i) for i in range(VOCAB)}, open(os.path.join(OUTDIR, "indexToCode.pkl"), "wb"))
pickle.dump([f"label_{i}" for i in range(LABELS)], open(os.path.join(OUTDIR, "idToLabel.pkl"), "wb"))

nv = [len(p["visits"]) for p in halo]
vl = [len(v) for p in halo for v in p["visits"]]
print(f"patients={len(halo)} (train {len(train)}/val {len(val)}/test {len(test)}) | "
      f"visits/pt avg {np.mean(nv):.2f} max {max(nv)} | codes/visit avg {np.mean(vl):.1f} max {max(vl)}")
print(f"==> set config.py: code_vocab_size={VOCAB}, total_vocab_size={VOCAB + LABELS + 3}")
