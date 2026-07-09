"""
G3 — does endogenous critic-as-guidance reduce clinical inconsistency at
generation time, WITHOUT collapsing fidelity?

Method: gradient guidance. The consistency critic takes a soft multi-hot record
and is differentiable; at each AR decoding step we take d(critic)/d(code) at the
partial record (one backward pass scores ALL candidate codes at once, and is
per-code marginal-sensitive — fixing G1's whole-record bluntness) and add
gamma * grad to the LM logits for in-modality candidates.

Rigor:
  - guide with critic-A, EVALUATE coherence with a held-out critic-B (trained on
    a DISJOINT half) + a critic-free rule metric (rate of "impossible" diag-drug
    pairs: frequent-each, zero-co-occurrence-in-real). No self-evaluation loop.
  - report fidelity (per-code prevalence Pearson vs real, avg counts) at every
    gamma so we see the coherence↑ / fidelity↓ trade-off.
  - baselines: unguided (gamma=0) and post-hoc critic-A filter (Coogee-style).

Reuses the trained AR backbone (g3_ar_ckpt.pt) + MIMIC-IV pkls.
"""
import os, sys, json, time, random, argparse
from _env import ROOT
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import (GPT, load_visit_codes, prevalence,
                            SP, CAP, RANGES, MODS, VOCAB, MAXLEN, DATA)

OUTDIR = ROOT
GUIDE_MODS = {"drug", "proc", "lab"}   # diag = context, generated unguided


# ---------------- critic (same MLP family as G1) ----------------
class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(VOCAB, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)


def multihot_batch(recs, idx, device):
    # build on CPU with a single scatter, then move once (per-element writes to a
    # CUDA tensor are catastrophically slow — one kernel+sync each).
    rows, cols = [], []
    for bi, ri in enumerate(idx):
        r = recs[ri]
        for m in MODS:
            for c in r[m]:
                rows.append(bi); cols.append(c)
    x = torch.zeros(len(idx), VOCAB)
    if rows:
        x[torch.tensor(rows), torch.tensor(cols)] = 1.0
    return x.to(device)


def corrupt(rec, donor, mod):
    out = {m: rec[m] for m in MODS}
    out[mod] = donor[mod]
    return out


def train_critic(visits, device, epochs, bs, seed, tag, t0):
    rng = random.Random(seed)
    recs, ys = [], []
    for r in visits:
        recs.append(r); ys.append(1.0)
        m = rng.choice(MODS)
        recs.append(corrupt(r, visits[rng.randrange(len(visits))], m)); ys.append(0.0)
    y = torch.tensor(ys, device=device)
    model = Critic().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    order = list(range(len(recs)))
    for ep in range(epochs):
        model.train(); rng.shuffle(order); tot = 0.0
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            xb = multihot_batch(recs, idx, device)
            loss = F.binary_cross_entropy_with_logits(model(xb), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        print(f"  critic-{tag} epoch {ep+1}/{epochs} loss={tot/len(order):.4f} [{time.time()-t0:.0f}s]")
    model.eval()
    return model


# ---------------- batched scaffold-constrained sampler with gradient guidance ----------------
def pad_right(seqs, device):
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), SP["pad"], dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s, device=device)
    lens = torch.tensor([len(s) for s in seqs], device=device)
    return x, lens


@torch.no_grad()
def _lm_last_logits(gpt, seqs, device):
    x, lens = pad_right(seqs, device)
    logits = gpt(x)                       # [B,L,V]
    return logits[torch.arange(len(seqs), device=device), lens - 1]   # [B,V]


def generate(gpt, critic, n, device, gamma=0.0, bs=256, temp=1.0):
    """Vectorized scaffold-constrained sampler with normalized gradient guidance.
    Preallocated [B,MAXLEN] buffer; forward only up to current max length."""
    gpt.eval()
    out = []
    for s0 in range(0, n, bs):
        B = min(bs, n - s0)
        bidx = torch.arange(B, device=device)
        buf = torch.full((B, MAXLEN), SP["pad"], dtype=torch.long, device=device)
        buf[:, 0] = SP["bos"]
        length = torch.ones(B, dtype=torch.long, device=device)
        partial = torch.zeros(B, VOCAB, device=device)
        recs = [{m: [] for m in MODS} for _ in range(B)]
        for m in MODS:
            lo, hi = RANGES[m]
            buf[bidx, length] = SP[f"{m}_start"]; length += 1
            active = torch.ones(B, dtype=torch.bool, device=device)
            use_guide = gamma > 0 and m in GUIDE_MODS
            end_id = SP[f"{m}_end"]
            for _step in range(CAP[m]):
                if not bool(active.any()):
                    break
                Lmax = int(length.max())
                with torch.no_grad():
                    logits = gpt(buf[:, :Lmax])
                last = logits[bidx, length - 1] / temp            # [B,V]
                if use_guide:
                    x = partial.clone().requires_grad_(True)
                    g = torch.autograd.grad(critic(x).sum(), x)[0]
                    g[:, :17] = 0.0
                    g = g / (g.std(dim=1, keepdim=True) + 1e-6)   # per-seq normalize -> gamma interpretable
                    last = last + gamma * g
                mask = torch.full((B, VOCAB), float("-inf"), device=device)
                mask[:, lo:hi + 1] = 0.0
                mask[:, end_id] = 0.0
                last = last + mask
                last[partial.bool()] = float("-inf")              # no repeats
                p = torch.softmax(last, -1)
                nxt = torch.multinomial(p, 1).squeeze(1)          # [B]
                writ = active & (nxt != end_id)
                wi = writ.nonzero(as_tuple=True)[0]
                if wi.numel():
                    partial[wi, nxt[wi]] = 1.0
                    buf[wi, length[wi]] = nxt[wi]
                    length[wi] += 1
                    for b in wi.tolist():
                        recs[b][m].append(int(nxt[b]))
                active = active & (nxt != end_id)
            buf[bidx, length] = end_id; length += 1
        out.extend(recs)
    return out


# ---------------- eval ----------------
def build_impossible_pairs(visits, n_pairs=50):
    diag_freq, drug_freq, cooc = defaultdict(int), defaultdict(int), defaultdict(set)
    for r in visits:
        ds, ms = set(r["diag"]), set(r["drug"])
        for a in ds: diag_freq[a] += 1
        for b in ms: drug_freq[b] += 1
        for a in ds: cooc[a] |= ms
    thr = max(20, int(0.01 * len(visits)))
    dc = sorted([a for a, f in diag_freq.items() if f >= thr], key=lambda a: -diag_freq[a])[:150]
    mc = sorted([b for b, f in drug_freq.items() if f >= thr], key=lambda b: -drug_freq[b])[:150]
    pairs = []
    for a in dc:
        for b in mc:
            if b not in cooc[a]:
                pairs.append((a, b)); break
        if len(pairs) >= n_pairs:
            break
    return pairs


def impossible_rate(recs, pairs):
    """mean count of impossible (diag a, drug b) pairs present per record."""
    tot = 0
    for r in recs:
        ds, ms = set(r["diag"]), set(r["drug"])
        tot += sum(1 for a, b in pairs if a in ds and b in ms)
    return tot / max(1, len(recs))


@torch.no_grad()
def critic_score(critic, recs, device, bs=512):
    sc = []
    for s in range(0, len(recs), bs):
        idx = list(range(s, min(s + bs, len(recs))))
        x = multihot_batch(recs, idx, device)
        sc.append(torch.sigmoid(critic(x)).cpu().numpy())
    return float(np.concatenate(sc).mean())


def fidelity(recs, real_prev):
    gp = prevalence(recs)
    keep = (real_prev > 0) | (gp > 0)
    return float(np.corrcoef(real_prev[keep], gp[keep])[0, 1])


def avg_counts(recs):
    return {m: round(float(np.mean([len(r[m]) for r in recs])), 2) for m in MODS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default=os.path.join(OUTDIR, "g3_ar_ckpt.pt"))
    ap.add_argument("--train_visits", type=int, default=30000)
    ap.add_argument("--critic_epochs", type=int, default=12)
    ap.add_argument("--n_sample", type=int, default=1000)
    ap.add_argument("--gammas", default="0,3,8,20")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_filter", action="store_true", help="skip expensive post-hoc filter baseline")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    print(f"device={device}")

    # AR backbone
    ck = torch.load(args.ckpt, map_location=device)
    gpt = GPT(**ck["cfg"]).to(device); gpt.load_state_dict(ck["model"]); gpt.eval()

    # visits: split disjoint halves for critic-A (guide) and critic-B (eval)
    tr = load_visit_codes("train", args.train_visits, rng)
    te = load_visit_codes("test", 4000, rng)
    half = len(tr) // 2
    crit_A = train_critic(tr[:half], device, args.critic_epochs, 256, seed=1, tag="A(guide)", t0=t0)
    crit_B = train_critic(tr[half:], device, args.critic_epochs, 256, seed=2, tag="B(eval)", t0=t0)

    pairs = build_impossible_pairs(tr, n_pairs=50)
    real_prev = prevalence(te)
    real_imp = impossible_rate(te, pairs)
    print(f"\nimpossible pairs={len(pairs)}  real-data impossible-rate={real_imp:.4f}  [{time.time()-t0:.0f}s]")

    conditions = {}
    # unguided + guided sweep
    for g in [float(x) for x in args.gammas.split(",")]:
        recs = generate(gpt, crit_A, args.n_sample, device, gamma=g)
        conditions[f"gamma={g}"] = recs
        print(f"  generated gamma={g}  [{time.time()-t0:.0f}s]")
    # post-hoc filter baseline: generate 3x unguided, keep top-n by critic-A
    if not args.no_filter:
        big = generate(gpt, crit_A, args.n_sample * 3, device, gamma=0.0)
        sc = []
        with torch.no_grad():
            for s in range(0, len(big), 512):
                idx = list(range(s, min(s + 512, len(big))))
                sc.append(torch.sigmoid(crit_A(multihot_batch(big, idx, device))).cpu().numpy())
        sc = np.concatenate(sc)
        top = list(np.argsort(-sc)[:args.n_sample])
        conditions["posthoc_filter"] = [big[i] for i in top]
        print(f"  post-hoc filter built  [{time.time()-t0:.0f}s]")

    rows = {}
    for name, recs in conditions.items():
        rows[name] = {
            "impossible_rate": round(impossible_rate(recs, pairs), 4),
            "criticB_meanscore": round(critic_score(crit_B, recs, device), 4),
            "fidelity_prev_pearson": round(fidelity(recs, real_prev), 4),
            "avg_counts": avg_counts(recs),
        }
    base = rows["gamma=0.0"]
    criticB_real = round(critic_score(crit_B, te, device), 4)
    # HEADROOM: does the unguided backbone actually produce critic-B-detectable
    # inconsistency vs real held-out data? (positive gap = there is something to fix)
    headroom = round(criticB_real - base["criticB_meanscore"], 4)
    res = {
        "real_reference": {"impossible_rate": round(real_imp, 4),
                           "criticB_meanscore": criticB_real,
                           "avg_counts": avg_counts(te)},
        "headroom_criticB_real_minus_unguided": headroom,
        "conditions": rows,
        "n_sample": args.n_sample, "n_impossible_pairs": len(pairs),
        "runtime_s": round(time.time() - t0, 1), "device": str(device),
    }
    print("\n===== G3 RESULTS =====")
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(OUTDIR, "g3_results.json"), "w"), indent=2)

    # verdict: a guided condition cuts impossible-rate >=25% vs unguided AND
    # raises held-out critic-B AND keeps fidelity Pearson >= 0.95.
    passed = []
    for name, r in rows.items():
        if name.startswith("gamma=") and name != "gamma=0.0":
            cut = (base["impossible_rate"] - r["impossible_rate"]) / max(1e-9, base["impossible_rate"])
            if cut >= 0.25 and r["criticB_meanscore"] > base["criticB_meanscore"] and r["fidelity_prev_pearson"] >= 0.95:
                passed.append((name, round(cut, 3)))
    print("\nG3 VERDICT:", "PASS " + str(passed) if passed
          else "FAIL (no gamma cut inconsistency >=25% while keeping fidelity & raising critic-B)")
    print(f"saved -> {os.path.join(OUTDIR, 'g3_results.json')}")


if __name__ == "__main__":
    main()
