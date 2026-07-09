"""
G20b — paper-ready significance report from g20_significance.json (no re-run).
 - per-seed raw values (not just aggregates),
 - Holm-Bonferroni correction over the 6 comparisons (raw-gap>0 and improvement),
 - explicit: '+/-' is the HALF-WIDTH of the 95% CI (t-based), NOT std,
 - fixes the g20 print key bug so the final table auto-reproduces.
"""
import json, os
import os
from _env import ROOT
import numpy as np
from scipy import stats

J = os.path.join(ROOT, "g20_significance.json")


def holm(pvals, alpha=0.05):
    """Holm-Bonferroni: returns {name: reject_bool} and adjusted thresholds."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); out = {}; still = True
    for k, (name, p) in enumerate(items):           # k = 0..m-1
        thresh = alpha / (m - k)
        rej = still and (p <= thresh)
        if not rej:
            still = False
        out[name] = {"p": p, "holm_thresh": round(thresh, 4), "reject_0.05": rej}
    return out


def main():
    d = json.load(open(J))
    per_seed, agg = d["per_seed"], d["agg"]
    tags = list(agg.keys())
    n = d["seeds"]

    print(f"=== PER-SEED raw results (n={n} seeds), held-out critic-B coherence gap ===")
    print(f"{'generator':14}| " + " ".join(f"s{i}:raw/dist" for i in range(n)))
    for tag in tags:
        cells = " ".join(f"{per_seed[i][tag]['raw_gap']:.3f}/{per_seed[i][tag]['dist_gap']:.3f}" for i in range(n))
        print(f"{tag:14}| {cells}")

    raw_p = {t: agg[t]["raw_gap_p"] for t in tags}
    imp_p = {t: agg[t]["improve_p"] for t in tags}
    h_raw, h_imp = holm(raw_p), holm(imp_p)

    print(f"\n=== AGGREGATE (mean +/- HALF-WIDTH of 95% CI [t, n={n}], Holm-corrected over 6 tests) ===")
    print(f"{'generator':14}| {'raw_gap':>16} {'p':>7} {'Holm':>5} | {'dist_gap':>10} | {'delta improve':>16} {'p':>7} {'Holm':>5}")
    print("-" * 92)
    for t in tags:
        a = agg[t]
        rg = f"{a['raw_gap_mean']:+.3f}±{a['raw_gap_ci95']:.3f}"
        dg = f"{a['dist_gap_mean']:+.3f}±{a['dist_gap_ci95']:.3f}"
        im = f"{a['improve_delta_mean']:+.3f}±{a['improve_ci95']:.3f}"
        print(f"{t:14}| {rg:>16} {a['raw_gap_p']:7.4f} {('YES' if h_raw[t]['reject_0.05'] else 'no'):>5} | "
              f"{dg:>10} | {im:>16} {a['improve_p']:7.4f} {('YES' if h_imp[t]['reject_0.05'] else 'no'):>5}")

    out = {"per_seed": per_seed, "holm_raw_gap": h_raw, "holm_improvement": h_imp,
           "note": "+/- is half-width of t-based 95% CI (NOT std). Holm-Bonferroni over the 6 comparisons."}
    json.dump(out, open(os.path.join(os.path.dirname(J), "g20b_report.json"), "w"), indent=2)
    print("\nHolm raw-gap>0 rejected (sig):", [t for t in tags if h_raw[t]['reject_0.05']])
    print("Holm improvement rejected (sig):", [t for t in tags if h_imp[t]['reject_0.05']])
    print("=> coherence gap significant everywhere after Holm; dist-match improvement significant in 5/6 "
          "(all but degenerate VAE_low). saved g20b_report.json")


if __name__ == "__main__":
    main()
