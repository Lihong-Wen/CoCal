# CoCal: Coherence Calibration for Synthetic Multimodal EHR

![CoCal pipeline](assets/cocal_pipeline.png)

Reference implementation. CoCal is a **generator-agnostic, gradient-free, post-hoc cohort
calibration** method for synthetic EHR: it trains an endogenous, instance-level
cross-modal *coherence critic* (real vs. modality-swapped-real, no external knowledge
graph or LLM), then selects a synthetic subset whose coherence-score **distribution** and
code **marginals** match a held-out real calibration set — *matching* the real coherence
distribution rather than *maximizing* the critic score.

## Installation
```
pip install -r requirements.txt          # Python 3.10; developed with torch 2.5.1+cu121
```

## Quick start (no real data needed)
```
python smoke_test.py
```
Generates tiny toy data and runs the full evaluation end-to-end in seconds. It also checks
that the pipeline **refuses to run without the patient-disjoint split** (see Protocol).

## Data layout
All scripts resolve their data root from the `COCAL_ROOT` environment variable (default:
the directory containing this package):
```
export COCAL_ROOT=/path/to/data          # holds the record pickles, data/mimic4/, figs/
```
A generator's **record pickle** is a dict
`{order, vocab_sizes, real, real_train, synth}`, where each record is
`{modality: [local_code_ids]}`. This pickle is the only interface between the generators
and CoCal. Producing it for the published baselines is described in `MODELS.md`.

## Reproducing the results

**Published models** (PromptEHR / MSIC / HALO) — coherence, fidelity, utility and
near-duplication tables:
```
python make_patient_counts.py                      # per-patient record counts -> *_patient_counts.json
python standard_metrics.py --rec <model>_records.pkl --name <NAME> --select <M> \
       --patient_counts <model>_records_patient_counts.json
```
`--select` (output budget M): 1000 for PromptEHR/HALO, 375 for MSIC. Pre-computed result
JSONs are in `results/`. `--patient_counts` takes a JSON list of per-patient record counts
in `real`-record order, summing to `len(real)`; any patient-disjoint grouping is valid.

**Controlled generators** (AR / medGAN / VAE, six settings) + significance:
```
python significance.py --seeds 5                   # multi-seed gaps + bootstrap CIs
python significance_report.py                       # Holm-corrected significance
```

**Component ablation** (quantile-quota vs. score-maximization; marginal correction):
```
python ablation.py
```

**Figures** — each `fig_*.py` reads the JSON/NPZ produced above and writes to `figs/`.

## Protocol (important)
- **Patient-disjoint calibration/evaluation is mandatory.** Calibration targets are read
  from `R_cal`; every reported metric is computed on a **patient-disjoint** `R_test`.
  `standard_metrics.py` raises if `--patient_counts` is not supplied — it never silently
  falls back to using the test set for calibration.
- **Two independent critics.** Selection uses a calibration critic; evaluation uses a
  separate critic trained on disjoint real records.
- **DCR is a near-duplication sanity check, not a privacy guarantee.**

## Package layout
```
standard_metrics.py        main evaluation (coherence gap, KS, W1, Uni/Bi-R2, TSTR, DCR)
make_patient_counts.py     per-patient record counts for the patient-disjoint split
eval_pipeline.py           coherence critic, scoring, corruption, prevalence
distmatch.py               distribution-matching cohort selection (the core of CoCal)
significance.py            controlled AR/medGAN/VAE settings, multi-seed + bootstrap
significance_report.py     Holm-corrected significance report
ablation.py                component ablation
consistency_critic.py      critic validity: per-modality detection AUROC
discriminator_control.py   critic validity: coherence vs. generation-fidelity axis
clinical_validity.py       critic validity: drug-diagnosis dose-response probe
headroom_vs_datasize.py    coherence gap vs. training scale
ar_backbone.py, guided_decode.py, medgan.py, vae.py   controlled generators
constrained_selection.py, recomposition.py, soft_ensemble.py,
ladder_ab.py, ladder_c.py, finegrained_critic.py,
guidance_lowresource.py, finegrained_headroom_lowres.py   supplementary analyses
promptehr_mimic3_{build,run,eval}.py, promptehr_compat.py  PromptEHR wrappers
fig_*.py                   figure scripts
models/                    HALO / MSIC build+generate wrappers (need upstream repos; see MODELS.md)
results/                   pre-computed metric JSONs for the published models
smoke_test.py              end-to-end toy-data test
_env.py                    COCAL_ROOT resolution
```

See `MODELS.md` for the third-party generators.
