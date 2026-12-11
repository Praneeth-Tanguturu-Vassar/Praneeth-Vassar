"""
constants.py — Band layout and normalisation constants for VGE-2.

SOURCE: Copied from agri_embed_finetune/agri_embed/constants.py
DO NOT modify BAND_MEAN, BAND_STD, or BAND_GROUPS.
These define the input distribution the checkpoint weights were trained on.
Changing them makes the teacher checkpoint produce garbage outputs.

17-channel layout (index → meaning):
  0  VV       — Sentinel-1 VV backscatter (dB)
  1  VH       — Sentinel-1 VH backscatter (dB)
  2  B2       — Sentinel-2 Blue (490 nm)
  3  B3       — Sentinel-2 Green (560 nm)
  4  B4       — Sentinel-2 Red (665 nm)
  5  B5       — Sentinel-2 Red Edge 1 (705 nm)
  6  B6       — Sentinel-2 Red Edge 2 (740 nm)
  7  B7       — Sentinel-2 Red Edge 3 (783 nm)
  8  B8       — Sentinel-2 NIR 10m (842 nm)
  9  B8A      — Sentinel-2 NIR 20m (865 nm)
  10 B11      — Sentinel-2 SWIR 1 (1610 nm)
  11 B12      — Sentinel-2 SWIR 2 (2190 nm)
  12 ERA5_P   — Monthly total precipitation (m)
  13 ERA5_T   — 2m temperature (K)
  14 ELEV     — SRTM elevation (m)
  15 SLOPE    — SRTM slope (degrees)
  16 NDVI     — Computed: (B8 - B4) / (B8 + B4), clipped to [-1, 1]
"""
from collections import OrderedDict

import numpy as np

# ---------------------------------------------------------------------------
# Band group definitions (must match checkpoint key order exactly)
# ---------------------------------------------------------------------------
BAND_GROUPS = OrderedDict(
    [
        ("S1",         [0, 1]),
        ("S2_RGB",     [2, 3, 4]),
        ("S2_Red_Edge",[5, 6, 7]),
        ("S2_NIR_10m", [8]),
        ("S2_NIR_20m", [9]),
        ("S2_SWIR",    [10, 11]),
        ("ERA5",       [12, 13]),
        ("SRTM",       [14, 15]),
        ("NDVI",       [16]),
    ]
)

NUM_BANDS        = 17
NUM_DW_CLASSES   = 9
DW_MISSING       = 9    # sentinel value: "no Dynamic World observation for this timestep"

# Individual index sets (for reference in data prep scripts)
S1_IDX      = [0, 1]
S2_IDX      = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
S2_BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
ERA5_IDX    = [12, 13]
SRTM_IDX    = [14, 15]
NDVI_IDX    = 16
OPTICAL_IDX = S2_IDX + [NDVI_IDX]

# ---------------------------------------------------------------------------
# Per-band normalization statistics (z-score: (x - mean) / std)
# These were computed over the global GEE training distribution.
# ---------------------------------------------------------------------------
BAND_MEAN = np.array(
    [-11.20, -17.62, 1569.71, 1389.93, 1322.61, 1584.53, 2210.25,
     2476.76, 2418.51, 2558.97, 1651.67, 1072.92, 0.068, 278.15,
     1163.5,  6.3,    0.36],
    dtype=np.float32,
)

BAND_STD = np.array(
    [4.50, 5.02, 874.37, 916.35, 930.45, 959.13, 1001.67, 992.52,
     1007.36, 1026.64, 914.87, 823.01, 0.085, 14.5, 733.5, 7.1, 0.21],
    dtype=np.float32,
)

# ESA WorldCover v200 class codes
WORLDCOVER_CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
WORLDCOVER_NAMES = ["tree", "shrub", "grass", "cropland", "built", "bare",
                    "snow_ice", "water", "wetland", "mangrove", "moss_lichen"]


def normalize(x_raw: np.ndarray) -> np.ndarray:
    """
    Convert raw physical values to z-scored values.

    Args:
        x_raw: (..., 17) array of raw physical values.
                NaN values are preserved (they represent missing observations).

    Returns:
        (..., 17) float32 z-scored array. NaN where input was NaN.
    """
    return (x_raw - BAND_MEAN) / BAND_STD
