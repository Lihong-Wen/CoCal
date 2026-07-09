"""
MSIC (AAAI'24, symptom->diagnosis->medication) baseline -> coherence records on MIMIC-III.

Loads MSIC's bundled data + a TRAINED MSIC checkpoint, runs the model's cross-modal
generation (model(input, inference=True, only_pred=True)) on held-out patients, and
emits per-visit multimodal RECORDS {sym,diag,med} for the SAME coherence-critic eval
used for PromptEHR -- promptehr_mimic3_eval.py is generic (reads order+vocab_sizes
from the pkl), so it consumes this unchanged.

SYNTH = fully-predicted visits (i>=1). Visit 0's sym/diag are the REAL seed (only med
is predicted there), so visit 0 is EXCLUDED to keep synth purely model-generated.
REAL  = real visits (real_test from the test split; real_train from the train split to
        train the coherence critic, disjoint from real_test).

Run in the `msic` env with cwd = the MSIC repo dir (so `from model import ...` and the
relative ./biobart-v2-base + ./data paths resolve):
  cd aaai/code/MSIC
  python msic_run.py --ckpt data/log_our_model/<model>.pt --cuda 0 --include_eval \
                     --out ../../promptehr_mimic3_records_msic.pkl
then eval (llmdt), forcing M < synth pool so dist-match actually selects:
  python ../promptehr_mimic3_eval.py --rec aaai/promptehr_mimic3_records_msic.pkl --select <pool//3>
"""
import os, sys, argparse, pickle, time
_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE); sys.path.insert(0, _HERE)   # model.py uses relative ./biobart-v2-base + ./data
import torch, dill
from model import HealthConditionModel

ORDER = ["sym", "diag", "med"]


def flatten_real(patients):
    """real visits -> records {sym,diag,med} as sorted-unique int lists (drop empty)."""
    recs = []
    for p in patients:
        for visit in p:
            adm = visit[0]  # [sym, diag, med] (integer index lists)
            rec = {ORDER[k]: sorted({int(c) for c in adm[k]}) for k in range(3)}
            if sum(len(rec[m]) for m in ORDER) > 0:
                recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data/records_final_mimic3.pkl")
    ap.add_argument("--voc", default="./data/voc_final_mimic3.pkl")
    ap.add_argument("--ckpt", required=True, help="trained MSIC checkpoint .pt")
    ap.add_argument("--cuda", type=int, default=0)
    ap.add_argument("--include_eval", action="store_true",
                    help="also generate on the eval split for a bigger synth pool")
    ap.add_argument("--out", default="../../promptehr_mimic3_records_msic.pkl")
    ap.add_argument("--data_seed", type=int, default=-1, help="if>=0, shuffle patients before split; MUST match the value used in msic_train.py")
    args = ap.parse_args()
    t0 = time.time()

    # ---- data + vocab (mirror generate.py main) ----
    data = dill.load(open(args.data, "rb"))
    data = [i for i in data if len(i) <= 5]
    if args.data_seed >= 0:
        import random as _r; _r.Random(args.data_seed).shuffle(data)   # MUST match msic_train.py --data_seed
    voc = dill.load(open(args.voc, "rb"))
    sym_voc, diag_voc, med_voc = voc["sym_voc"], voc["diag_voc"], voc["med_voc"]
    voc_size = (len(sym_voc.idx2word), len(diag_voc.idx2word), len(med_voc.idx2word))

    split = int(len(data) * 4 / 5)
    data_train = data[:split]
    rest = data[split:]
    half = len(rest) // 2
    data_test, data_eval = rest[:half], rest[half:]
    gen_patients = data_test + (data_eval if args.include_eval else [])

    device = torch.device(f"cuda:{args.cuda}")
    model = HealthConditionModel(voc_size, emb_dim=256, device=device).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=f"cuda:{args.cuda}"))
    model.eval()
    print(f"voc_size sym/diag/med = {voc_size} | gen_patients={len(gen_patients)} "
          f"(test {len(data_test)}{'+eval '+str(len(data_eval)) if args.include_eval else ''})", flush=True)

    # ---- generate: collect fully-predicted visits (i>=1) as synth records ----
    synth = []
    with torch.no_grad():
        for input in gen_patients:                      # one patient = list of visits
            outs = model(input, inference=True, only_pred=True)
            sym_preds, diag_preds, med_preds = outs[0][0], outs[1][0], outs[2][0]
            for i, (ps, pd, pm) in enumerate(zip(sym_preds, diag_preds, med_preds)):
                if i == 0:
                    continue                            # visit0 sym/diag are real seed
                rec = {"sym": sorted({int(c) for c in ps}),
                       "diag": sorted({int(c) for c in pd}),
                       "med": sorted({int(c) for c in pm})}
                if sum(len(rec[m]) for m in ORDER) > 0:
                    synth.append(rec)

    real_test = flatten_real(data_test)
    real_train = flatten_real(data_train)
    print(f"records: real_test={len(real_test)} real_train={len(real_train)} "
          f"synth={len(synth)} [{time.time()-t0:.0f}s]", flush=True)

    out = {"real": real_test, "real_train": real_train, "synth": synth, "order": ORDER,
           "vocab_sizes": {"sym": voc_size[0], "diag": voc_size[1], "med": voc_size[2]},
           "meta": {"ckpt": args.ckpt, "include_eval": args.include_eval,
                    "n_gen_patients": len(gen_patients), "runtime_s": round(time.time() - t0, 1)}}
    pickle.dump(out, open(args.out, "wb"))
    print(f"[done] saved {args.out}  [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
