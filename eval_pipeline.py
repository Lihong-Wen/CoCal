"""
Unified coherence-gap evaluation harness — applies our endogenous coherence
metric (a RECIPE, not a fixed critic) to ANY generator's output, in its native
modality format. For each generator: train a corruption-discriminator on its REAL
records, then measure how much less coherent its SYNTHETIC output is.

Records are generic: each a dict {modality_name: [code_ids]}. Works for our
diag/drug/proc/lab, MSIC's sym/diag/med, EHRPD's etc. — just pass the modality
list + vocab size. Cross-generator comparison uses the (generator-relative)
coherence_gap = critic(real) - critic(synthetic), plus standard fidelity/diversity.

evaluate_generator(real_train, real_test, synth, mods, vocab, device) -> dict
"""
import random
import os
from _env import ROOT
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def _mh_matrix(recs, mods, vocab):
    """dense multihot [N, vocab] built ONCE on CPU (fast scatter), then sliced/moved."""
    rows, cols = [], []
    for bi, r in enumerate(recs):
        for m in mods:
            for c in r[m]:
                rows.append(bi); cols.append(int(c))
    x = torch.zeros(len(recs), vocab)
    if rows:
        x[torch.tensor(rows), torch.tensor(cols)] = 1.0
    return x


class Critic(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(vocab, 512), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _corrupt(reals, mods, rng):
    out = []
    for r in reals:
        donor = reals[rng.randrange(len(reals))]
        mm = rng.choice(mods)
        out.append({m: (donor[m] if m == mm else r[m]) for m in mods})
    return out


def train_critic(pos, neg, mods, vocab, device, epochs=14, bs=256, seed=0):
    rng = random.Random(seed)
    X = torch.cat([_mh_matrix(pos, mods, vocab), _mh_matrix(neg, mods, vocab)], 0)   # built once
    y = torch.tensor([1.0] * len(pos) + [0.0] * len(neg))
    model = Critic(vocab).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    order = list(range(X.shape[0]))
    for ep in range(epochs):
        model.train(); rng.shuffle(order)
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            loss = F.binary_cross_entropy_with_logits(model(X[idx].to(device)), y[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


@torch.no_grad()
def cscore(model, recs, mods, vocab, device, bs=512):
    X = _mh_matrix(recs, mods, vocab)
    out = []
    for s in range(0, X.shape[0], bs):
        out.append(torch.sigmoid(model(X[s:s + bs].to(device))).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def prevalence(recs, mods, vocab):
    cnt = np.zeros(vocab)
    for r in recs:
        for m in mods:
            for c in r[m]:
                cnt[int(c)] += 1
    return cnt / max(1, len(recs))


def coverage(recs, mods):
    s = set()
    for r in recs:
        for m in mods:
            s.update(r[m])
    return len(s)


def pairwise_jaccard(recs, mods, rng, n=400):
    if len(recs) < 2:
        return float("nan")
    sets = [set().union(*[set(r[m]) for m in mods]) if any(r[m] for m in mods) else set() for r in recs]
    sims = []
    for _ in range(n):
        i, j = rng.sample(range(len(sets)), 2)
        u = len(sets[i] | sets[j])
        sims.append(len(sets[i] & sets[j]) / u if u else 0.0)
    return float(np.mean(sims))


def evaluate_generator(real_train, real_test, synth, mods, vocab, device, epochs=14, seed=0, name=""):
    """coherence-gap + fidelity + diversity for one generator (generator-relative)."""
    rng = random.Random(seed)
    crit = train_critic(real_train, _corrupt(real_train, mods, rng), mods, vocab, device, epochs, seed=seed)
    s_real = cscore(crit, real_test, mods, vocab, device)
    s_syn = cscore(crit, synth, mods, vocab, device)
    y = np.r_[np.ones(len(s_real)), np.zeros(len(s_syn))]
    au = float(roc_auc_score(y, np.r_[s_real, s_syn]))
    rp, sp = prevalence(real_test, mods, vocab), prevalence(synth, mods, vocab)
    keep = (rp > 0) | (sp > 0)
    fid = float(np.corrcoef(rp[keep], sp[keep])[0, 1])
    return {"name": name,
            "critic_real": round(float(s_real.mean()), 4),
            "critic_synth": round(float(s_syn.mean()), 4),
            "coherence_gap": round(float(s_real.mean() - s_syn.mean()), 4),
            "auroc_real_vs_synth": round(au, 4),
            "fidelity_prev_pearson": round(fid, 4),
            "coverage_synth": coverage(synth, mods), "coverage_real": coverage(real_test, mods),
            "jaccard_synth": round(pairwise_jaccard(synth, mods, rng), 4),
            "jaccard_real": round(pairwise_jaccard(real_test, mods, rng), 4),
            "n_real": len(real_test), "n_synth": len(synth)}


# ---- self-test on our own AR generator (validates the harness) ----
if __name__ == "__main__":
    import os, sys, json
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ar_backbone import GPT, load_visit_codes, RANGES, MODS, VOCAB
    from guided_decode import generate
    OUTDIR = ROOT
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(0)
    pool = load_visit_codes("train", 10000, rng)
    test = load_visit_codes("test", 1500, rng)
    print("self-test: our AR generator via generic harness", flush=True)
    for N, ck in [(500, "g6_ar_N500.pt"), (2000, "g6_ar_N2000.pt")]:
        c = torch.load(os.path.join(OUTDIR, ck), map_location=dev)
        gpt = GPT(**c["cfg"]).to(dev); gpt.load_state_dict(c["model"]); gpt.eval()
        synth = generate(gpt, None, 800, dev, gamma=0.0, bs=256)
        r = evaluate_generator(pool[:8000], test, synth, MODS, VOCAB, dev, name=f"ourAR_N{N}")
        print(json.dumps(r), flush=True)
