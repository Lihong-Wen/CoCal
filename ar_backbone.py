"""
G3 step 1 — minimal autoregressive backbone over MIMIC-IV visit token sequences.

A small decoder-only transformer we fully control: samplable by construction,
and the scaffold-constrained sampler here is where FUDGE-style critic guidance
will plug in next (reweight in-modality code logits by the consistency critic).

This file only builds + trains + samples the UNGUIDED backbone and sanity-checks
that generated visits have realistic per-code prevalence (fidelity floor). No
guidance yet. Reuses the existing MedDiTPro MIMIC-IV pkls + global vocab.
"""
import pickle, json, math, random, argparse, time
import os
from _env import ROOT
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = os.path.join(ROOT, "data", "mimic4")
OUTDIR = ROOT
VOCAB = 4598
RANGES = {"diag": (17, 1154), "drug": (1155, 2952), "proc": (2953, 3701), "lab": (3702, 4597)}
MODS = ["diag", "drug", "proc", "lab"]
SP = {"pad": 0, "bos": 2, "eos": 3,
      "diag_start": 5, "diag_end": 6, "drug_start": 7, "drug_end": 8,
      "proc_start": 9, "proc_end": 10, "lab_start": 11, "lab_end": 12}
CAP = {"diag": 25, "drug": 50, "proc": 15, "lab": 60}   # per-modality truncation
MAXLEN = 200


def load_visit_codes(split, max_visits, rng, with_pid=False):
    d = pickle.load(open(f"{DATA}\\mimic_iv_icd9_{split}_ehr.pkl", "rb"))
    out, pids = [], []
    for pid, p in d.items():
        for vid in p["visit_order"]:
            v = p["visits"][vid]
            rec = {}
            for m in MODS:
                lo, hi = RANGES[m]
                codes = sorted(c for c in (v.get(f"{m}_code", []) or []) if lo <= c <= hi)
                rec[m] = codes[:CAP[m]]
            if rec["diag"] and sum(1 for m in MODS if rec[m]) >= 2:
                out.append(rec); pids.append(pid)
    # shuffle via an index permutation so (out, pids) stay aligned; RNG consumption is
    # identical to the old rng.shuffle(out) => without with_pid the result is unchanged.
    order = list(range(len(out))); rng.shuffle(order)
    out = [out[i] for i in order][:max_visits]
    if with_pid:
        pids = [pids[i] for i in order][:max_visits]
        return out, pids
    return out


def rec_to_seq(rec):
    seq = [SP["bos"]]
    for m in MODS:
        seq.append(SP[f"{m}_start"])
        seq.extend(rec[m])
        seq.append(SP[f"{m}_end"])
    seq.append(SP["eos"])
    return seq[:MAXLEN]


def pad_batch(seqs, device):
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), SP["pad"], dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x.to(device)


class Block(nn.Module):
    def __init__(self, d, h, p=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))

    def forward(self, x, causal):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab=VOCAB, d=256, layers=4, heads=4, maxlen=MAXLEN):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.maxlen = maxlen

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        causal = torch.triu(torch.full((T, T), float("-inf"), device=idx.device), 1)
        for b in self.blocks:
            x = b(x, causal)
        return self.head(self.lnf(x))


def train(model, seqs, device, epochs, bs, lr, t0):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    order = list(range(len(seqs)))
    rng = random.Random(0)
    for ep in range(epochs):
        model.train(); rng.shuffle(order); tot = 0.0; nb = 0
        for s in range(0, len(order), bs):
            batch = [seqs[i] for i in order[s:s + bs]]
            x = pad_batch(batch, device)
            logits = model(x[:, :-1])
            tgt = x[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1),
                                   ignore_index=SP["pad"])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        print(f"  epoch {ep+1}/{epochs} loss={tot/nb:.4f}  [{time.time()-t0:.0f}s]")


@torch.no_grad()
def sample_visits(model, n, device, temp=1.0):
    """Scaffold-constrained: force modality boundaries, sample codes within each
    modality's id range (no repeats within a modality). Returns list of recs."""
    model.eval()
    recs = []
    for _ in range(n):
        seq = [SP["bos"]]
        rec = {m: [] for m in MODS}
        for m in MODS:
            lo, hi = RANGES[m]
            seq.append(SP[f"{m}_start"])
            used = set()
            for _step in range(CAP[m]):
                x = torch.tensor([seq[-MAXLEN:]], device=device)
                logits = model(x)[0, -1] / temp
                # allow only this modality's codes + its end token
                mask = torch.full((VOCAB,), float("-inf"), device=device)
                mask[lo:hi + 1] = 0.0
                mask[SP[f"{m}_end"]] = 0.0
                lg = logits + mask
                for c in used:
                    lg[c] = float("-inf")
                p = torch.softmax(lg, -1)
                nxt = int(torch.multinomial(p, 1))
                if nxt == SP[f"{m}_end"]:
                    break
                used.add(nxt); rec[m].append(nxt); seq.append(nxt)
            seq.append(SP[f"{m}_end"])
        seq.append(SP["eos"])
        recs.append(rec)
    return recs


def prevalence(recs):
    cnt = np.zeros(VOCAB)
    for r in recs:
        for m in MODS:
            for c in r[m]:
                cnt[c] += 1
    return cnt / max(1, len(recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--train_visits", type=int, default=40000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--n_sample", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", default="g3_ar_ckpt.pt")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    print(f"device={device}")

    tr = load_visit_codes("train", args.train_visits, rng)
    te = load_visit_codes("test", 4000, rng)
    seqs = [rec_to_seq(r) for r in tr]
    print(f"train visits={len(tr)}  avg seq len={np.mean([len(s) for s in seqs]):.1f}")

    model = GPT(d=args.d, layers=args.layers, heads=args.heads).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GPT params={n_params/1e6:.1f}M")
    train(model, seqs, device, args.epochs, args.bs, args.lr, t0)

    # sanity: generated vs real per-code prevalence
    gen = sample_visits(model, args.n_sample, device, temp=1.0)
    real_prev = prevalence(te)
    gen_prev = prevalence(gen)
    keep = (real_prev > 0) | (gen_prev > 0)
    pear = float(np.corrcoef(real_prev[keep], gen_prev[keep])[0, 1])
    # spearman via rank
    from scipy.stats import spearmanr
    spear = float(spearmanr(real_prev[keep], gen_prev[keep]).correlation)
    # avg codes/visit per modality, gen vs real
    def avg_counts(recs):
        return {m: float(np.mean([len(r[m]) for r in recs])) for m in MODS}
    res = {
        "n_params_M": round(n_params / 1e6, 2),
        "train_visits": len(tr), "epochs": args.epochs,
        "prevalence_pearson_gen_vs_real": round(pear, 4),
        "prevalence_spearman_gen_vs_real": round(spear, 4),
        "avg_codes_real": {k: round(v, 2) for k, v in avg_counts(te).items()},
        "avg_codes_gen": {k: round(v, 2) for k, v in avg_counts(gen).items()},
        "runtime_s": round(time.time() - t0, 1),
        "device": str(device),
    }
    print("\n===== AR BACKBONE SANITY =====")
    print(json.dumps(res, indent=2))
    json.dump(res, open(f"{OUTDIR}\\g3_ar_sanity.json", "w"), indent=2)
    torch.save({"model": model.state_dict(),
                "cfg": {"d": args.d, "layers": args.layers, "heads": args.heads}},
               f"{OUTDIR}\\{args.save}")
    print(f"\nsaved ckpt -> {OUTDIR}\\{args.save}")
    print("PASS (usable backbone)" if pear >= 0.8 else "WEAK (prevalence corr low — train more / check)")


if __name__ == "__main__":
    main()
