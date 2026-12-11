"""
data_prep — Data preparation package for GEE→SDP Knowledge Distillation.

Subpackages:
    apis/   Open-Meteo ERA5 + AWS Terrarium SRTM API cache.
            Shared by BOTH the GEE teacher pipeline and the SDP student pipeline
            so the same climate/terrain values are used on both sides.

    gee/    Re-exports from the root-level gee/ package (GEE teacher data extraction).
            Run gee_extract.py at the project root to download teacher training data.

    sdp/    SDP student data preparation: reads local S2+S1 GeoTIFF tiles, applies
            dekad compositing (SCL cloud masking), and assembles NPZ shards.

Main script:
    prepare_sdp_geotiff.py  — Scan SDP GeoTIFF directories and produce NPZ shards.
                              Run from the project root (GEE_SDP_KD/).
"""
