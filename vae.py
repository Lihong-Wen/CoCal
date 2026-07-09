"""
G19 — MIMIC-IV main table v2: 3 generator families (AR, medGAN, VAE) x {full, low},
ONE ensemble (selection) + held-out critic-B (eval) + KS/Wasserstein. Method =
ensemble-selected hard distribution-matching (the default we settled on).

VAE: standard ELBO multi-hot generator (captures marginals, mode-averaging blur ->
expected to show a coherence gap like AR/medGAN). Third family confirms the pattern.

Columns per generator x regime: raw / naive top-K (Coogee-style post-hoc filter, overshoots) / dist-match
(ours). Story: every family has a coherence gap (bigger low-res); naive overshoots;
ensemble dist-match pulls toward real (partial at low-res, support-bounded).
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, MODS, VOCAB
from guided_decode import generate as ar_generate
from eval_pipeline import train_critic, cscore, prevalence, _mh_matrix, _corrupt, pairwise_jaccard
from medgan import train_medgan, generate_medgan, mh_to_rec, _fid
from distmatch import dist_match_select
from soft_ensemble import ens_score, metrics

OUTDIR = ROOT


class VAE(nn.Module):
    def __init__(self, vocab, h=256, z=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(vocab, h), nn.ReLU())
        self.mu = nn.Linear(h, z); self.lv = nn.Linear(h, z)
        self.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, vocab))
        self.z = z

    def forward(self, x):
        he = self.enc(x); mu = self.mu(he); lv = self.lv(he)
        zz = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        return self.dec(zz), mu, lv


def train_vae(realX, device, epochs=80, bs=512, beta=0.5, t0=0):
    m = VAE(realX.shape[1]).to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    N = realX.shape[0]; idx = list(range(N)); rng = random.Random(0)
    for ep in range(epochs):
        m.train(); rng.shuffle(idx)
        for s in range(0, N, bs):
            xb = realX[idx[s:s + bs]].to(device)
            rec, mu, lv = m(xb)
            bce = F.binary_cross_entropy_with_logits(rec, xb, reduction="sum") / xb.shape[0]
            kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp()) / xb.shape[0]
            loss = bce + beta * kl
            opt.zero_grad(); loss.backward(); opt.step()
    print(f"  VAE trained (ELBO~{loss.item():.1f})  [{time.time()-t0:.0f}s]", flush=True)
    return m


@torch.no_grad()
def generate_vae(m, n, device, bs=512):
    m.eval(); recs = []
    for s in range(0, n, bs):
        b = min(bs, n - s)
        probs = torch.sigmoid(m.dec(torch.randn(b, m.z, device=device))).cpu().numpy()
        for p in probs:
            x = (np.random.rand(len(p)) < p).astype(np.int8); x[:17] = 0
            recs.append(mh_to_rec(x))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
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
    ens = [train_critic(pool[i * 8000:(i + 1) * 8000], _corrupt(pool[i * 8000:(i + 1) * 8000], MODS, rng),
                        MODS, VOCAB, device, seed=10 + i) for i in range(3)]
    critB = train_critic(pool[24000:32000], _corrupt(pool[24000:32000], MODS, rng), MODS, VOCAB, device, seed=99)
    real_ens = ens_score(ens, test, device)
    realB = cscore(critB, test, MODS, VOCAB, device)
    print(f"ensemble(real)={real_ens.mean():.3f} critB(real)={realB.mean():.3f}  [{time.time()-t0:.0f}s]", flush=True)

    def ar_pool(ck):
        c = torch.load(os.path.join(OUTDIR, ck), map_location=device)
        m = GPT(**c["cfg"]).to(device); m.load_state_dict(c["model"]); m.eval()
        return ar_generate(m, None, args.n_gen, device, gamma=0.0, bs=64)

    pools = {}
    for tag, ck in [("AR_full(40k)", "g3_ar_ckpt.pt"), ("AR_low(2k)", "g6_ar_N2000.pt")]:
        print(f"gen {tag}...", flush=True); pools[tag] = ar_pool(ck)
    for tag, ntr in [("medGAN_full(20k)", 20000), ("medGAN_low(2k)", 2000)]:
        print(f"gen {tag}...", flush=True)
        ae, g = train_medgan(_mh_matrix(pool[:ntr], MODS, VOCAB), device, t0=t0)
        pools[tag] = generate_medgan(ae, g, args.n_gen, device)
    for tag, ntr in [("VAE_full(20k)", 20000), ("VAE_low(2k)", 2000)]:
        print(f"gen {tag}...", flush=True)
        vae = train_vae(_mh_matrix(pool[:ntr], MODS, VOCAB), device, t0=t0)
        pools[tag] = generate_vae(vae, args.n_gen, device)

    rows = {}
    for tag, p in pools.items():
        sEns = ens_score(ens, p, device)
        naive = [p[i] for i in np.argsort(-sEns)[:args.select]]
        hard = dist_match_select(p, sEns, real_ens, real_prev, args.select)
        rows[tag] = {"raw": metrics(critB, p, realB, real_prev, device, rng),
                     "naive_topK": metrics(critB, naive, realB, real_prev, device, rng),
                     "dist_match": metrics(critB, hard, realB, real_prev, device, rng)}

    res = {"ensemble_real": round(float(real_ens.mean()), 4), "critB_real": round(float(realB.mean()), 4),
           "real_jac": round(pairwise_jaccard(test, MODS, rng), 4), "rows": rows, "runtime_s": round(time.time() - t0, 1)}
    json.dump(res, open(os.path.join(OUTDIR, "g19_main_table_v2.json"), "w"), indent=2)

    print(f"\n===== MIMIC-IV MAIN TABLE v2 (3 families; eval=held-out critB={realB.mean():.3f}, real_jac={res['real_jac']:.3f}) =====", flush=True)
    print(f"{'generator':16} {'method':11}| {'gap':>7} {'KS':>6} {'Wass':>6} {'fid':>6} {'jac':>6}", flush=True)
    print("-" * 64, flush=True)
    for tag, conds in rows.items():
        for cond in ["raw", "naive_topK", "dist_match"]:
            m = conds[cond]
            print(f"{tag:16} {cond:11}| {m['gap']:+7.3f} {m['KS']:6.3f} {m['Wass']:6.3f} {m['fid']:6.3f} {m['jac']:6.3f}", flush=True)
        print("-" * 64, flush=True)


if __name__ == "__main__":
    main()
