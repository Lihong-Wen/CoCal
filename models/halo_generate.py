"""
Generate synthetic MULTIMODAL patients from a trained HALO, decode the combined-vocab
codes back to per-modality records, build real_train/real_test records from the HALO
datasets, and save the eval-contract pkl (same shape as PromptEHR/MSIC) for the
coherence eval + standard metrics. Self-chdirs to the HALO repo root.
  python halo_generate.py --ckpt ./save/halo_model --n 4000
"""
import os, sys, pickle, argparse
import numpy as np, torch
_HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(_HERE); sys.path.insert(0, _HERE)
from tqdm import tqdm
from model import HALOModel
from config import HALOConfig

ORDER = ["diag", "prod", "med", "lab"]
SIZES = {"diag": 1000, "prod": 500, "med": 1000, "lab": 290}
OFF, _o = {}, 0
for _m in ORDER:
    OFF[_m] = _o; _o += SIZES[_m]
VOCAB = _o  # 2790; combined-vocab offsets IDENTICAL to halo_build_mm + eval offsetter


def decode_visit(codes):
    rec = {m: [] for m in ORDER}
    for c in codes:
        c = int(c)
        for m in ORDER:
            if OFF[m] <= c < OFF[m] + SIZES[m]:
                rec[m].append(c - OFF[m]); break
    return {m: sorted(set(rec[m])) for m in ORDER}


def flatten(patients):
    recs = []
    for p in patients:
        for v in p["visits"]:
            rec = decode_visit(v)
            if sum(len(rec[m]) for m in ORDER) > 0:
                recs.append(rec)
    return recs


def sample_sequence(model, length, context, batch_size, device, config):
    empty = torch.zeros((1, 1, config.total_vocab_size), device=device, dtype=torch.float32).repeat(batch_size, 1, 1)
    context = torch.tensor(context, device=device, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1)
    prev = context.unsqueeze(1)
    with torch.no_grad():
        for _ in range(length - 1):
            prev = model.sample(torch.cat((prev, empty), dim=1), True)
            if torch.sum(torch.sum(prev[:, :, config.code_vocab_size + config.label_vocab_size + 1], dim=1).bool().int(), dim=0).item() == batch_size:
                break
    return prev.cpu().detach().numpy()


def convert(ehrs, config):
    out = []
    for ehr in ehrs:
        vis = []
        for j in range(2, len(ehr)):
            indices = np.nonzero(ehr[j])[0]
            vo, end = [], False
            for idx in indices:
                if idx < config.code_vocab_size:
                    vo.append(int(idx))
                elif idx == config.code_vocab_size + config.label_vocab_size + 1:
                    end = True
            if vo:
                vis.append(vo)
            if end:
                break
        out.append({"visits": vis})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./save/halo_model")
    ap.add_argument("--n", type=int, default=4000, help="#synthetic patients to generate")
    ap.add_argument("--out", default=r"<COCAL_ROOT>\halo_mimic3_records.pkl")
    args = ap.parse_args()
    config = HALOConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HALOModel(config).to(device)
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"]); model.eval()
    print(f"loaded {args.ckpt} | vocab {config.code_vocab_size} | generating n={args.n}", flush=True)

    stoken = np.zeros(config.total_vocab_size); stoken[config.code_vocab_size + config.label_vocab_size] = 1
    synth = []
    for i in tqdm(range(0, args.n, config.sample_batch_size)):
        bs = min(args.n - i, config.sample_batch_size)
        e = sample_sequence(model, config.n_ctx, stoken, bs, device, config)
        synth += convert(e, config)
    synth_recs = flatten(synth)

    real_train = flatten(pickle.load(open("./data/trainDataset.pkl", "rb")))
    real_test = flatten(pickle.load(open("./data/testDataset.pkl", "rb")))
    print(f"records: real_test={len(real_test)} real_train={len(real_train)} synth={len(synth_recs)} "
          f"(from {len(synth)} synth patients)", flush=True)

    out = {"real": real_test, "real_train": real_train, "synth": synth_recs, "order": ORDER,
           "vocab_sizes": SIZES, "meta": {"ckpt": args.ckpt, "n_gen_patients": args.n}}
    pickle.dump(out, open(args.out, "wb"))
    print(f"[done] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
