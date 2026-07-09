"""
Discriminator control — is the coherence critic a DISTINCT axis from a plain
real/fake fidelity discriminator, or does "coherence" just collapse into fidelity?

  C_coh : real(+)  vs  corrupted-real(-)   [our coherence critic; cross-modal swap]
  D_fid : real(+)  vs  unguided-generated(-) [GAN-style fidelity discriminator]

Decisive probe = CORRUPTED-REAL: distributionally real (every code from a real
record), only the cross-modal coupling is broken.
  - C_coh should catch it (AUROC high).
  - D_fid catches it ONLY if a real/fake discriminator happens to learn cross-modal
    features. If D_fid is ~blind to corrupted-real (AUROC ~0.5) while C_coh is high,
    coherence is a genuinely separate axis -> supports B.

Also reports Spearman correlation of C_coh vs D_fid scores on a mixed pool
(low correlation = the two rank records differently = distinct axes).
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guided_decode import (Critic, multihot_batch, corrupt, generate,
                              load_visit_codes, MODS, VOCAB)
from ar_backbone import GPT

OUTDIR = ROOT


def make_corrupted(reals, rng):
    out = []
    for r in reals:
        donor = reals[rng.randrange(len(reals))]
        out.append(corrupt(r, donor, rng.choice(MODS)))
    return out


def train_disc(pos, neg, device, epochs, bs, seed, tag, t0):
    rng = random.Random(seed)
    recs = list(pos) + list(neg)
    y = torch.tensor([1.0] * len(pos) + [0.0] * len(neg), device=device)
    model = Critic().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    order = list(range(len(recs)))
    for ep in range(epochs):
        model.train(); rng.shuffle(order); tot = 0.0
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            loss = F.binary_cross_entropy_with_logits(
                model(multihot_batch(recs, idx, device)), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if ep == 0 or ep == epochs - 1:
            print(f"  {tag} epoch {ep+1}/{epochs} loss={tot/len(order):.4f} [{time.time()-t0:.0f}s]")
    model.eval()
    return model


@torch.no_grad()
def score(model, recs, device, bs=512):
    out = []
    for s in range(0, len(recs), bs):
        idx = list(range(s, min(s + bs, len(recs))))
        out.append(torch.sigmoid(model(multihot_batch(recs, idx, device))).cpu().numpy())
    return np.concatenate(out)


def auroc(model, pos, neg, device):
    sp, sn = score(model, pos, device), score(model, neg, device)
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    return float(roc_auc_score(y, np.r_[sp, sn]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default=os.path.join(OUTDIR, "g3_ar_ckpt.pt"))
    ap.add_argument("--train_visits", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--n_gen", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    print(f"device={device}")

    ck = torch.load(args.ckpt, map_location=device)
    gpt = GPT(**ck["cfg"]).to(device); gpt.load_state_dict(ck["model"]); gpt.eval()

    real_tr = load_visit_codes("train", args.train_visits, rng)
    real_te = load_visit_codes("test", 3000, rng)
    print(f"real train={len(real_tr)} test={len(real_te)}  [{time.time()-t0:.0f}s]")

    # generated pool (large internal batch to cut sequential forwards under GPU contention)
    gen = generate(gpt, None, args.n_gen, device, gamma=0.0, bs=1024)
    g_tr, g_te = gen[:int(len(gen) * 0.75)], gen[int(len(gen) * 0.75):]
    print(f"generated={len(gen)} (train {len(g_tr)} / eval {len(g_te)})  [{time.time()-t0:.0f}s]", flush=True)

    # balance: train BOTH critics on the SAME number of real positives (= #generated train)
    k = len(g_tr)
    real_tr_bal = real_tr[:k]
    corr_tr = make_corrupted(real_tr_bal, rng)   # C_coh negatives
    corr_te = make_corrupted(real_te, rng)        # held-out decisive probe

    print(f"balanced train N={k}/side; training C_coh (real vs corrupted) + D_fid (real vs generated)...", flush=True)
    C_coh = train_disc(real_tr_bal, corr_tr, device, args.epochs, 256, seed=1, tag="C_coh", t0=t0)
    D_fid = train_disc(real_tr_bal, g_tr, device, args.epochs, 256, seed=2, tag="D_fid", t0=t0)

    # ---- the four AUROCs on held-out eval sets ----
    res = {
        "C_coh": {
            "auroc_real_vs_corrupted": round(auroc(C_coh, real_te, corr_te, device), 4),
            "auroc_real_vs_generated": round(auroc(C_coh, real_te, g_te, device), 4),
        },
        "D_fid": {
            "auroc_real_vs_corrupted": round(auroc(D_fid, real_te, corr_te, device), 4),
            "auroc_real_vs_generated": round(auroc(D_fid, real_te, g_te, device), 4),
        },
    }
    # score correlation on a mixed pool (real + corrupted + generated, held-out)
    pool = list(real_te) + list(corr_te) + list(g_te)
    sc_coh, sc_fid = score(C_coh, pool, device), score(D_fid, pool, device)
    res["spearman_Ccoh_vs_Dfid_on_pool"] = round(float(spearmanr(sc_coh, sc_fid).correlation), 4)
    res["mean_scores"] = {
        "C_coh": {"real": round(float(score(C_coh, real_te, device).mean()), 4),
                  "corrupted": round(float(score(C_coh, corr_te, device).mean()), 4),
                  "generated": round(float(score(C_coh, g_te, device).mean()), 4)},
        "D_fid": {"real": round(float(score(D_fid, real_te, device).mean()), 4),
                  "corrupted": round(float(score(D_fid, corr_te, device).mean()), 4),
                  "generated": round(float(score(D_fid, g_te, device).mean()), 4)},
    }
    res["runtime_s"] = round(time.time() - t0, 1)

    # verdict: coherence is a DISTINCT axis iff the fidelity discriminator is ~blind
    # to cross-modal corruption (D_fid on corrupted-real near chance), the coherence
    # critic catches it clearly better, AND the two critics are decorrelated.
    dcorr_C = res["C_coh"]["auroc_real_vs_corrupted"]
    dcorr_D = res["D_fid"]["auroc_real_vs_corrupted"]
    sp = abs(res["spearman_Ccoh_vs_Dfid_on_pool"])
    distinct = (dcorr_D <= 0.60) and (dcorr_C - dcorr_D >= 0.15) and (sp <= 0.25)
    res["VERDICT_coherence_distinct_from_fidelity"] = bool(distinct)

    print("\n===== DISCRIMINATOR CONTROL =====")
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(OUTDIR, "g3_discriminator_control.json"), "w"), indent=2)
    print("\nVERDICT:",
          f"DISTINCT (C_coh catches corrupted-real {dcorr_C}, D_fid blind {dcorr_D}) — coherence != fidelity"
          if distinct else
          f"NOT distinct (C_coh {dcorr_C} vs D_fid {dcorr_D}) — coherence overlaps fidelity, rethink")


if __name__ == "__main__":
    main()
