"""
G5 — does coherence headroom GROW in the low-resource regime?

Hypothesis: a generator trained on less data produces less clinically coherent
records -> a fixed coherence critic detects a bigger gap real-vs-generated ->
guidance would have a larger target. If true, B's strongest setting is
low-resource EHR synthesis (ties to the DCT-GAN low-resource line).

Design: ONE fixed coherence critic (trained on 20k real vs corrupted-real).
Train the AR backbone on N in {500, 2k, 8k, 40k} visits (smaller N gets more
epochs to converge). For each N, generate samples and measure with the SAME
critic: headroom = score(real_test) - score(gen_N), AUROC(real_test vs gen_N),
plus fidelity (per-code prevalence Pearson) and avg code counts (to spot
degenerate/memorizing models).
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, rec_to_seq, train as train_ar, prevalence
from guided_decode import generate, MODS, VOCAB
from discriminator_control import train_disc, auroc, make_corrupted, score

OUTDIR = ROOT
EPOCHS_BY_N = {500: 40, 2000: 25, 8000: 15, 40000: 10}   # smaller N -> more epochs to converge


def fidelity(recs, real_prev):
    gp = prevalence(recs)
    keep = (real_prev > 0) | (gp > 0)
    return float(np.corrcoef(real_prev[keep], gp[keep])[0, 1])


def avg_counts(recs):
    return {m: round(float(np.mean([len(r[m]) for r in recs])), 2) for m in MODS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt40k", default=os.path.join(OUTDIR, "g3_ar_ckpt.pt"))
    ap.add_argument("--sizes", default="500,2000,8000,40000")
    ap.add_argument("--critic_train", type=int, default=20000)
    ap.add_argument("--critic_epochs", type=int, default=14)
    ap.add_argument("--n_gen", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    t0 = time.time()
    print(f"device={device}", flush=True)

    pool = load_visit_codes("train", 40000, rng)
    real_test = load_visit_codes("test", 3000, rng)
    print(f"pool={len(pool)} test={len(real_test)}  [{time.time()-t0:.0f}s]", flush=True)

    # fixed coherence critic
    crit_real = pool[:args.critic_train]
    crit = train_disc(crit_real, make_corrupted(crit_real, rng), device,
                      args.critic_epochs, 256, seed=7, tag="C_fixed", t0=t0)
    real_prev = prevalence(real_test)
    base_real = float(score(crit, real_test, device).mean())
    print(f"fixed critic trained; score(real_test)={base_real:.4f}  [{time.time()-t0:.0f}s]", flush=True)

    rows = []
    for N in [int(x) for x in args.sizes.split(",")]:
        if N >= 40000 and os.path.exists(args.ckpt40k):
            ck = torch.load(args.ckpt40k, map_location=device)
            gpt = GPT(**ck["cfg"]).to(device); gpt.load_state_dict(ck["model"]); gpt.eval()
            note = "loaded g3_ar_ckpt.pt"
        else:
            ep = EPOCHS_BY_N.get(N, 12)
            seqs = [rec_to_seq(r) for r in pool[:N]]
            gpt = GPT(d=256, layers=4, heads=4).to(device)
            train_ar(gpt, seqs, device, ep, 64, 3e-4, t0)
            note = f"trained {ep}ep on {N}"
        gen = generate(gpt, None, args.n_gen, device, gamma=0.0, bs=1024)
        gs = float(score(crit, gen, device).mean())
        au = float(auroc(crit, real_test, gen, device))
        row = {"N": N, "headroom_real_minus_gen": round(base_real - gs, 4),
               "auroc_real_vs_gen": round(au, 4), "gen_critic_score": round(gs, 4),
               "fidelity_prev_pearson": round(fidelity(gen, real_prev), 4),
               "avg_counts": avg_counts(gen), "note": note}
        rows.append(row)
        print(f"  N={N}: headroom={row['headroom_real_minus_gen']} auroc(real|gen)={row['auroc_real_vs_gen']} "
              f"fidelity={row['fidelity_prev_pearson']}  [{time.time()-t0:.0f}s]", flush=True)

    res = {"score_real_test": round(base_real, 4), "rows": rows,
           "n_gen": args.n_gen, "runtime_s": round(time.time() - t0, 1)}
    print("\n===== G5 HEADROOM vs DATA SIZE =====", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "g5_headroom_vs_datasize.json"), "w"), indent=2)

    hs = [(r["N"], r["headroom_real_minus_gen"], r["auroc_real_vs_gen"], r["fidelity_prev_pearson"]) for r in rows]
    grows = hs[0][1] > hs[-1][1] and hs[0][2] > hs[-1][2]
    print("\nVERDICT:", "headroom GROWS as data shrinks -> low-resource is B's setting"
          if grows else "headroom does NOT grow at low data (check fidelity for degeneracy)", flush=True)


if __name__ == "__main__":
    main()
