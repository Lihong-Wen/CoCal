# Generators

CoCal is **generator-agnostic**: it operates on each generator's *record pickle*, a dict
`{order, vocab_sizes, real, real_train, synth}` where `real`/`real_train`/`synth` are lists
of records `{modality: [local_code_ids]}`. Everything downstream of these pickles (the
critic, calibration, all tables/figures) is fully contained in this package.

## Controlled generators (included, self-contained)
Trained and evaluated end-to-end by `significance.py`:
- **AR** — `ar_backbone.py` (+ `guided_decode.py`)
- **medGAN** — `medgan.py`
- **VAE** — `vae.py`

## Published models (third-party — wrappers included, upstream required)
The three published baselines are the original authors' models; we only wrap them to emit
the record pickle. Obtain the upstream implementations from their respective papers:
- **PromptEHR** — `promptehr_mimic3_build.py`, `promptehr_mimic3_run.py` (needs the `promptehr` package)
- **HALO** — `models/halo_build_mm.py`, `models/halo_generate.py`
- **MSIC** — `models/msic_run.py`, `models/msic_train.py`

Set `MIMIC_III_DIR` (raw MIMIC-III root) and `COCAL_ROOT` (output root) before running the
wrappers. Documented reproduction fixes are described in the paper appendix. The wrappers
require the upstream repos; the emitted record pickles are the only interface the rest of
this package consumes.
