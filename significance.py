"""
G20 — multi-seed significance for the MIMIC-IV main table.

Per seed (varies: data split / critic training / generation sampling / medGAN+VAE
retraining): ensemble (3 critics) selection + held-out critic-B eval. For each
generator x regime record raw coherence gap and dist-match gap.

Report across seeds:
  - raw gap: mean +- 95% CI -> is the coherence gap significantly > 0?
  - improvement Delta = raw_gap - dist_gap: paired mean, 95% CI, p (t-test) ->
    is dist-match's recovery significant?
"""
import os, sys, json, time, random, argparse
from _env import ROOT
import numpy as np
import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ar_backbone import GPT, load_visit_codes, MODS, VOCAB
from guided_decode import generate as ar_generate
from eval_pipeline import train_critic, cscore, prevalence, _mh_matrix, _corrupt
from medgan import train_medgan, generate_medgan
from distmatch import dist_match_select
from soft_ensemble import ens_score
from vae import train_vae, generate_vae

OUTDIR = ROOT


def run_seed(seed, base_pool, real_cal, real_eval, real_prev, n_gen, select, device, t0):
    rng = random.Random(seed)
    torch.manual_seed(seed); np.random.seed(seed)
    pool = list(base_pool); rng.shuffle(pool)                       # vary data split
    ens = [train_critic(pool[i * 8000:(i + 1) * 8000], _corrupt(pool[i * 8000:(i + 1) * 8000], MODS, rng),
                        MODS, VOCAB, device, seed=10 + i + seed) for i in range(3)]
    critB = train_critic(pool[24000:32000], _corrupt(pool[24000:32000], MODS, rng), MODS, VOCAB, device, seed=99 + seed)
    real_ens = ens_score(ens, real_cal, device)                    # dist-match target score-dist (R_cal)
    realB = cscore(critB, real_eval, MODS, VOCAB, device)          # eval reference (R_eval), cal != test

    def gen_pool(kind, ck=None, ntr=None):
        if kind == "ar":
            c = torch.load(os.path.join(OUTDIR, ck), map_location=device)
            m = GPT(**c["cfg"]).to(device); m.load_state_dict(c["model"]); m.eval()
            return ar_generate(m, None, n_gen, device, gamma=0.0, bs=64)
        if kind == "medgan":
            ae, g = train_medgan(_mh_matrix(pool[:ntr], MODS, VOCAB), device, t0=t0)
            return generate_medgan(ae, g, n_gen, device)
        vae = train_vae(_mh_matrix(pool[:ntr], MODS, VOCAB), device, t0=t0)
        return generate_vae(vae, n_gen, device)

    specs = [("AR_full", "ar", "g3_ar_ckpt.pt", None), ("AR_low", "ar", "g6_ar_N2000.pt", None),
             ("medGAN_full", "medgan", None, 20000), ("medGAN_low", "medgan", None, 2000),
             ("VAE_full", "vae", None, 20000), ("VAE_low", "vae", None, 2000)]
    out = {}
    rb = float(realB.mean())
    for tag, kind, ck, ntr in specs:
        p = gen_pool(kind, ck, ntr)
        sEns = ens_score(ens, p, device)
        raw_gap = rb - float(cscore(critB, p, MODS, VOCAB, device).mean())
        dm = dist_match_select(p, sEns, real_ens, real_prev, select)
        dist_gap = rb - float(cscore(critB, dm, MODS, VOCAB, device).mean())
        out[tag] = {"raw_gap": raw_gap, "dist_gap": dist_gap}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n_gen", type=int, default=1500)
    ap.add_argument("--select", type=int, default=300)
    args = ap.parse_args()
    try: sys.stdout.reconfigure(encoding="utf-8")   # Windows cp1252 can't print the Delta/+- glyphs
    except Exception: pass
    device = torch.device(args.device); t0 = time.time()
    print(f"device={device} seeds={args.seeds}", flush=True)

    base = load_visit_codes("train", 40000, random.Random(0))
    test, test_pids = load_visit_codes("test", 2000, random.Random(1), with_pid=True)
    # patient-level cal/eval split (cal != test), matching the published-model protocol.
    uniq = list(dict.fromkeys(test_pids)); random.Random(2024).shuffle(uniq)
    cal_set = set(uniq[:len(uniq) // 2])
    real_cal = [test[i] for i in range(len(test)) if test_pids[i] in cal_set]
    real_eval = [test[i] for i in range(len(test)) if test_pids[i] not in cal_set]
    real_prev = prevalence(real_cal, MODS, VOCAB)   # dist-match target marginal (from R_cal)
    print(f"cal!=test patient split: R_cal={len(real_cal)} R_eval={len(real_eval)} "
          f"(patients {len(cal_set)}/{len(uniq) - len(cal_set)})", flush=True)

    per_seed = []
    for s in range(args.seeds):
        print(f"--- seed {s} ---", flush=True)
        per_seed.append(run_seed(s, base, real_cal, real_eval, real_prev, args.n_gen, args.select, device, t0))
        print(f"  seed {s} done [{time.time()-t0:.0f}s]", flush=True)

    tags = list(per_seed[0].keys())
    agg = {}
    for tag in tags:
        raw = np.array([d[tag]["raw_gap"] for d in per_seed])
        dist = np.array([d[tag]["dist_gap"] for d in per_seed])
        delta = raw - dist
        n = len(raw); tcrit = stats.t.ppf(0.975, n - 1)
        ci = lambda a: (round(float(a.mean()), 4), round(float(tcrit * a.std(ddof=1) / np.sqrt(n)), 4))
        rm, rci = ci(raw); dm_, dci = ci(dist); dem, deci = ci(delta)
        p_raw = float(stats.ttest_1samp(raw, 0).pvalue)        # raw gap > 0?
        p_delta = float(stats.ttest_1samp(delta, 0).pvalue)    # improvement != 0?
        agg[tag] = {"raw_gap_mean": rm, "raw_gap_ci95": rci, "raw_gap_p": round(p_raw, 4),
                    "dist_gap_mean": dm_, "dist_gap_ci95": dci,
                    "improve_delta_mean": dem, "improve_ci95": deci, "improve_p": round(p_delta, 4)}

    res = {"seeds": args.seeds, "per_seed": per_seed, "agg": agg, "runtime_s": round(time.time() - t0, 1)}
    json.dump(res, open(os.path.join(OUTDIR, "g20_significance.json"), "w"), indent=2)
    print(f"\n===== MULTI-SEED SIGNIFICANCE (n={args.seeds}, held-out critic-B) =====", flush=True)
    print(f"{'generator':14}| {'raw_gap(±CI)':>18} {'p>0':>6} | {'dist_gap(±CI)':>18} | {'Δ improve(±CI)':>18} {'p':>7}", flush=True)
    print("-" * 92, flush=True)
    for tag, a in agg.items():
        print(f"{tag:14}| {a['raw_gap_mean']:+.3f} ±{a['raw_gap_ci95'][1]:.3f}     {a['raw_gap_p']:6.4f} | "
              f"{a['dist_gap_mean']:+.3f} ±{a['dist_gap_ci95'][1]:.3f}     | "
              f"{a['improve_delta_mean']:+.3f} ±{a['improve_ci95'][1]:.3f}     {a['improve_p']:7.4f}", flush=True)
    print("\nraw_gap p<0.05 => coherence gap real; Δ improve >0 & p<0.05 => dist-match significantly recovers.", flush=True)


if __name__ == "__main__":
    main()
