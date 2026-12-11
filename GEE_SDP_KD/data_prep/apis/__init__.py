"""
data_prep/apis — Shared API cache for ERA5-Land and SRTM.

Both teacher (GEE) and student (SDP) pipelines call these modules
so climate and terrain data come from ONE source, eliminating that
part of the domain gap.

Modules:
    era5   Open-Meteo archive API  → monthly TP (m) and T2M (K)
    srtm   AWS Terrarium tiles     → elevation (m) and slope (°)
"""
from data_prep.apis.era5 import Era5Land
from data_prep.apis.srtm import Terrain

__all__ = ["Era5Land", "Terrain"]
