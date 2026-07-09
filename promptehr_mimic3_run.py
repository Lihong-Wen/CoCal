"""
PUBLISHED PromptEHR baseline on MIMIC-III (AAAI-27 coherence work).
Loads the parsed cache -> SequencePatient (4 modalities + age/gender prompts) ->
fit (GPU) -> predict synthetic -> flatten patients to per-visit multimodal RECORDS
-> save real (held-out) + synth records for the coherence-critic eval (run in llmdt).

Env: phr2 (tf 4.25.1 + promptehr_compat). Run:
  smoke: python aaai/code/promptehr_mimic3_run.py --cap 3000 --epoch 2 --n_gen 1500
  full : python aaai/code/promptehr_mimic3_run.py --epoch 10 --n_gen 4000
"""
import os, sys, pickle, time, random, argparse
from _env import ROOT
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from promptehr_compat import apply_promptehr_compat
apply_promptehr_compat()
from promptehr import PromptEHR, SequencePatient
from promptehr.data import Voc

CACHE = os.path.join(ROOT, "promptehr_mimic3_cache.pkl")
OUT = os.path.join(ROOT, "promptehr_mimic3_records.pkl")
ORDER = ["diag", "prod", "med", "lab"]
MAXV = 20


def build_voc(vocab):
    voc = {}
    for m in ORDER:
        v = Voc(); v.add_sentence([f"{m}_{i}" for i in range(len(vocab[m]["code2idx"]))]); voc[m] = v
    return voc


def to_sp(pats, num_mean, num_std, voc):
    visits, feats = [], []
    for p in pats:
        visits.append([[v[m] for m in ORDER] for v in p["visits"]])
        feats.append([(p["age"] - num_mean) / num_std, float(p["gender"])])
    x = np.asarray(feats, dtype="float32")
    return SequencePatient(
        data={"visit": visits, "v": visits, "y": None, "x": x, "n_num_feature": 1, "cat_cardinalities": [2]},
        metadata={"voc": voc, "visit": {"mode": "dense", "order": ORDER},
                  "n_num_feature": 1, "cat_cardinalities": [2], "max_visit": MAXV})


def flatten_records(visit_list):
    """patients -> per-visit multimodal records {mod: sorted unique idx}. Drops empty visits."""
    recs = []
    for patient in visit_list:
        for visit in patient:
            rec = {ORDER[i]: sorted({int(c) for c in visit[i]}) for i in range(len(ORDER))}
            if sum(len(rec[m]) for m in ORDER) > 0:
                recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=CACHE); ap.add_argument("--out", default=OUT)
    ap.add_argument("--cap", type=int, default=0, help="cap #patients (0=all) for smoke")
    ap.add_argument("--epoch", type=int, default=10); ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--n_gen", type=int, default=4000); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_per_sample", type=int, default=1, help="synth records per test patient; raise to grow pool >> select M")
    args = ap.parse_args()
    t0 = time.time(); rng = random.Random(args.seed)
    np.random.seed(args.seed); torch.manual_seed(args.seed)

    d = pickle.load(open(args.cache, "rb"))
    pats, vocab = d["patients"], d["vocab"]
    rng.shuffle(pats)
    if args.cap:
        pats = pats[:args.cap]
    n = len(pats); ntr, nva = int(n * 0.8), int(n * 0.1)
    tr, va, te = pats[:ntr], pats[ntr:ntr + nva], pats[ntr + nva:]
    ages = np.array([p["age"] for p in tr], dtype="float32")
    num_mean, num_std = float(ages.mean()), float(ages.std() + 1e-6)
    voc = build_voc(vocab)
    print(f"patients={n} (tr {len(tr)}/va {len(va)}/te {len(te)}) | vocab "
          f"{ {m: len(vocab[m]['code2idx']) for m in ORDER} } | age~{num_mean:.0f}+/-{num_std:.0f}", flush=True)

    train_sp, val_sp, test_sp = to_sp(tr, num_mean, num_std, voc), to_sp(va, num_mean, num_std, voc), to_sp(te, num_mean, num_std, voc)

    m = PromptEHR(code_type=ORDER, n_num_feature=1, cat_cardinalities=[2],
                  epoch=args.epoch, batch_size=args.batch_size, num_worker=0,
                  eval_step=999999, device="cuda:0", output_dir="./aaai/code/_phr2_mimic3_logs")
    print(f">>> fit (epoch={args.epoch}) ...", flush=True)
    m.fit(train_data=train_sp, val_data=val_sp)
    print(f">>> FIT DONE [{time.time()-t0:.0f}s]", flush=True)

    print(f">>> predict n={args.n_gen} ...", flush=True)
    syn = m.predict(test_data=test_sp, n=args.n_gen, n_per_sample=args.n_per_sample,
                    sample_config={"num_beams": 1, "top_k": 20, "temperature": 1.0})
    print(f">>> PREDICT DONE [{time.time()-t0:.0f}s]", flush=True)

    synth_recs = flatten_records(syn["visit"])
    real_recs = flatten_records([[[v[m] for m in ORDER] for v in p["visits"]] for p in te])
    # real_train = held-out-from-test real records to TRAIN the coherence critic (disjoint from real_test)
    real_train_recs = flatten_records([[[v[m] for m in ORDER] for v in p["visits"]] for p in tr])
    print(f"records: real_test={len(real_recs)} real_train={len(real_train_recs)} synth={len(synth_recs)}", flush=True)

    out = {"real": real_recs, "real_train": real_train_recs, "synth": synth_recs, "order": ORDER,
           "vocab_sizes": {m: len(vocab[m]["code2idx"]) for m in ORDER},
           "meta": {"epoch": args.epoch, "n_gen": args.n_gen, "cap": args.cap,
                    "n_patients": n, "runtime_s": round(time.time() - t0, 1)}}
    pickle.dump(out, open(args.out, "wb"))
    print(f"[done] saved {args.out}  [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
