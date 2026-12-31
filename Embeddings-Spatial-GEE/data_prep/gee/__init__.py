"""
data_prep/gee — GEE teacher-side data extraction.

This sub-package re-exports from the root-level gee/ package.
The actual GEE extraction code lives in gee/ at the project root (so gee_extract.py works without any import-path changes).

To run GEE extraction:
    python gee_extract.py --config configs/kd_sdp.yaml

To use programmatically:
    from data_prep.gee import ExtractConfig, run_sampled
    # or equivalently:
    from gee.extract import ExtractConfig, run_sampled
"""

from gee.composites import build_stack, plan_slots, band_names
from gee.extract import ExtractConfig, init_ee, run_sampled, debug_one, check_access, make_plan

__all__ = [
    "build_stack", "plan_slots", "band_names",
    "ExtractConfig", "init_ee", "run_sampled", "debug_one", "check_access", "make_plan",
]
