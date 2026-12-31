"""
GEE extraction subpackage for GEE_SDP_KD.

Adapted from agri_embed_finetune/agri_embed/gee/ (Rajesh's original code).
Provides GEE-side data extraction for the teacher model training data.

Usage:
    from gee.extract import ExtractConfig, init_ee, run_sampled, debug_one
    from gee.composites import build_stack, plan_slots
"""
from gee.composites import build_stack, plan_slots, band_names
from gee.extract import ExtractConfig, init_ee, run_sampled, debug_one, check_access

__all__ = [
    "build_stack", "plan_slots", "band_names",
    "ExtractConfig", "init_ee", "run_sampled", "debug_one", "check_access",
]
