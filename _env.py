"""Portable data-root resolution for the CoCal code package.

All scripts read data from / write outputs to ROOT. Override it with the COCAL_ROOT
environment variable; otherwise it defaults to the directory that CONTAINS this package.
Place the record pickles (`*_records*.pkl`), `data/mimic4/`, and let `figs/` be created
under ROOT. Example:  export COCAL_ROOT=/path/to/cocal_data
"""
import os

ROOT = os.environ.get("COCAL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
