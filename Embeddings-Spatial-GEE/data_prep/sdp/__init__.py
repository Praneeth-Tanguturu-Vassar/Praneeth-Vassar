"""
data_prep/sdp — SDP GeoTIFF reader and dekad compositor.

Modules:
    file_io       Shared rasterio utilities (read_to_grid, dataset cache).
    s2_reader     Scan S2 GeoTIFF directory tree + dekad composite with SCL masking.
    s1_reader     Scan S1 GeoTIFF directory tree + dekad composite with boxcar filter.
    tile_decoder  Decode pre-processed int16 .npy tiles (TileDecoder, plan_slots).

Directory layouts expected:
    S2: {s2_root}/{year}/{month:02d}/{day:02d}/{granule}/B02.tif, B03.tif, ...SCL.tif
    S1: {s1_root}/{year}/{month:02d}/{day:02d}/{granule}/VV.tif, VH.tif
"""

from data_prep.sdp.s2_reader import scan_s2_dir, s2_dekad_composite
from data_prep.sdp.s1_reader import scan_s1_dir, s1_dekad_composite
from data_prep.sdp.tile_decoder import TileDecoder, plan_slots

__all__ = [
    "scan_s2_dir", "s2_dekad_composite",
    "scan_s1_dir", "s1_dekad_composite",
    "TileDecoder", "plan_slots",
]
