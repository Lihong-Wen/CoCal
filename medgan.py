"""
G13 — medGAN (Choi et al. 2017) control generator on OUR MIMIC-IV (4-modal),
scored by the SAME critic as our AR. First external generator family for the
MIMIC-IV main table; expected to capture marginals (fidelity ok) but NOT
cross-modal joint structure (coherence gap) -> the point of the table.

medGAN = autoencoder (handles sparse discrete codes) + GAN in latent space.
Generates a binary multi-hot over the vocab; we split by code-id range back into
{diag,drug,proc,lab} -> same record format our critic scores.

Reports: medGAN coherence_gap + fidelity, then medGAN + our constrained selection
(plug-in improver) vs medGAN + naive top-K.
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import load_visit_codes, RANGES, MODS, VOCAB
from eval_pipeline import (train_critic, cscore, prevalence, _mh_matrix, _corrupt,
                           coverage, pairwise_jaccard)
from constrained_selection import constrained_select

OUTDIR = ROOT


def mh_to_rec(x):
    """binary vector [VOCAB] -> {modality: [code_ids]} by id range."""
    rec = {m: [] for m in MODS}
    nz = np.nonzero(x)[0]
    for c in nz:
        for m in MODS:
            lo, hi = RANGES[m]
            if lo <= c <= hi:
                rec[m].append(int(c)); break
    return rec


class AE(nn.Module):
    def __init__(self, vocab, h=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(vocab, h), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(h, vocab))   # logits; sigmoid at use
    def encode(self, x): return self.enc(x)
    def decode(self, z): return self.dec(z)


class Gen(nn.Module):
    def __init__(self, z=128, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z, h), nn.BatchNorm1d(h), nn.ReLU(),
                                 nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU())
        self.z = z
    def forward(self, n, device):
        return self.net(torch.randn(n, self.z, device=device))   # -> latent [n,h]


class Disc(nn.Module):
    def __init__(self, vocab, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(vocab * 2, h), nn.LeakyReLU(0.2),
                                 nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, 1))
    def forward(self, x):
        mb = x.mean(0, keepdim=True).expand_as(x)      # minibatch averaging (anti-collapse)
        return self.net(torch.cat([x, mb], 1)).squeeze(-1)


def train_medgan(realX, device, ae_epochs=60, gan_iters=3000, bs=512, t0=0):
    vocab = realX.shape[1]
    ae = AE(vocab).to(device); g = Gen().to(device); d = Disc(vocab).to(device)
    optA = torch.optim.Adam(ae.parameters(), 1e-3)
    # 1) pretrain autoencoder (BCE reconstruction of binary multi-hot)
    N = realX.shape[0]; idx = list(range(N)); rng = random.Random(0)
    for ep in range(ae_epochs):
        rng.shuffle(idx)
        for s in range(0, N, bs):
            xb = realX[idx[s:s + bs]].to(device)
            rec = ae.decode(ae.encode(xb))
            loss = F.binary_cross_entropy_with_logits(rec, xb)
            optA.zero_grad(); loss.backward(); optA.step()
    print(f"  AE pretrained (recon BCE={loss.item():.4f})  [{time.time()-t0:.0f}s]", flush=True)
    # 2) GAN in latent space; fine-tune decoder with generator
    optG = torch.optim.Adam(list(g.parameters()) + list(ae.dec.parameters()), 2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(d.parameters(), 2e-4, betas=(0.5, 0.999))
    for it in range(gan_iters):
        xr = realX[torch.randint(0, N, (bs,))].to(device)
        with torch.no_grad():
            xf = torch.sigmoid(ae.decode(g(bs, device)))
        # D step
        ld = F.binary_cross_entropy_with_logits(d(xr), torch.ones(bs, device=device)) + \
             F.binary_cross_entropy_with_logits(d(xf), torch.zeros(bs, device=device))
        optD.zero_grad(); ld.backward(); optD.step()
        # G step (+ decoder)
        xf2 = torch.sigmoid(ae.decode(g(bs, device)))
        lg = F.binary_cross_entropy_with_logits(d(xf2), torch.ones(bs, device=device))
        optG.zero_grad(); lg.backward(); optG.step()
        if it % 1000 == 0:
            print(f"  gan it={it} D={ld.item():.3f} G={lg.item():.3f}  [{time.time()-t0:.0f}s]", flush=True)
    return ae, g


@torch.no_grad()
def generate_medgan(ae, g, n, device, bs=512):
    recs = []
    for s in range(0, n, bs):
        b = min(bs, n - s)
        probs = torch.sigmoid(ae.decode(g(b, device))).cpu().numpy()
        for p in probs:
            x = (np.random.rand(len(p)) < p).astype(np.int8)     # Bernoulli sample
            x[:17] = 0                                            # no special tokens
            recs.append(mh_to_rec(x))
    return recs


def metrics(crit, recs, real_test, real_prev, device, rng):
    sr = cscore(crit, real_test, MODS, VOCAB, device)
    ss = cscore(crit, recs, MODS, VOCAB, device)
    return {"critic_real": round(float(sr.mean()), 4), "critic_synth": round(float(ss.mean()), 4),
            "coherence_gap": round(float(sr.mean() - ss.mean()), 4),
            "fidelity": round(_fid(recs, real_prev), 4),
            "coverage": coverage(recs, MODS), "jaccard": round(pairwise_jaccard(recs, MODS, rng), 4),
            "avg_codes": round(float(np.mean([sum(len(r[m]) for m in MODS) for r in recs])), 2)}


def _fid(recs, real_prev):
    sp = prevalence(recs, MODS, VOCAB)
    keep = (real_prev > 0) | (sp > 0)
    return float(np.corrcoef(real_prev[keep], sp[keep])[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--n_gen", type=int, default=2000)
    ap.add_argument("--select", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device); t0 = time.time()
    print(f"device={device}", flush=True)

    pool = load_visit_codes("train", 40000, rng)
    test = load_visit_codes("test", 2000, rng)
    real_prev = prevalence(test, MODS, VOCAB)
    realX = _mh_matrix(pool[:args.train], MODS, VOCAB)
    print(f"real train={args.train} test={len(test)}  [{time.time()-t0:.0f}s]", flush=True)

    ae, g = train_medgan(realX, device, t0=t0)
    medgan = generate_medgan(ae, g, args.n_gen, device)
    print(f"medGAN generated {len(medgan)}  [{time.time()-t0:.0f}s]", flush=True)

    # one coherence critic (same recipe as our AR table)
    crit = train_critic(pool[:15000], _corrupt(pool[:15000], MODS, rng), MODS, VOCAB, device, seed=1)
    sA = cscore(crit, medgan, MODS, VOCAB, device)

    res = {"medGAN_unguided": metrics(crit, medgan, test, real_prev, device, rng)}
    # + our constrained selection on medGAN's pool
    sel = constrained_select(medgan, sA, real_prev, args.select, 3.0)
    res["medGAN_constrained"] = metrics(crit, sel, test, real_prev, device, rng)
    # + naive top-K
    order = list(np.argsort(-sA)[:args.select])
    res["medGAN_naive_topK"] = metrics(crit, [medgan[i] for i in order], test, real_prev, device, rng)

    print("\n===== G13 medGAN (MIMIC-IV) =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g13_medgan.json"), "w"), indent=2)
    print(f"\nmedGAN: gap={res['medGAN_unguided']['coherence_gap']} fid={res['medGAN_unguided']['fidelity']} "
          f"avg_codes={res['medGAN_unguided']['avg_codes']} (real~76)", flush=True)
    print(f"  +constrained: gap={res['medGAN_constrained']['coherence_gap']} fid={res['medGAN_constrained']['fidelity']}", flush=True)


if __name__ == "__main__":
    main()
