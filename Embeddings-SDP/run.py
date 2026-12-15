"""
run.py — Entry point for the standalone Embeddings-SDP pipeline.

Usage
-----
    python run.py config.json

    # Or pass overrides on the command line (key=value pairs override the JSON):
    python run.py config.json n_months=6 workers=4

Config JSON
-----------
Required keys:
    s1_root      (str)  : Root directory of S1 GeoTIFFs (see layouts below).
    s2_root      (str)  : Root directory of S2 GeoTIFFs.
    startdate    (int)  : Period start as YYYYMMDD (rounded to month boundary).
    n_months     (int)  : Number of months (1–12).
    output_dir   (str)  : Where to write *_emb.tif tiles and VRT index files.
    weights_path (str)  : Path to VGE-2 encoder weights (.pt file).
    geojson      (str/dict): AOI as GeoJSON string, file path, or inline dict.
                            Accepts Feature, FeatureCollection, or bare geometry.

Optional keys:
    cache_dir           (str)   : ERA5 JSON + SRTM .npy cache (default: <output_dir>/cache).
    tile_px             (int)   : Tile size in pixels (default 512).
    workers             (int)   : Parallel tile-preparation workers (default 2).
    attention_budget_gb (float) : GPU memory budget for the encoder batch (default 1.0).
    mask_to_aoi         (bool)  : Mask pixels outside the AOI as NaN (default true).
    active              (dict)  : Per-modality on/off switches:
                                  {"S1": true, "S2": true, "ERA5": true,
                                   "SRTM": true, "DYNAMIC_WORLD": false}

S1 directory layouts (auto-detected)
-------------------------------------
Layout A — Standard (VV and VH inside the same granule directory):
    {s1_root}/{year}/{month}/{day}/{granule}/VV.tif
    {s1_root}/{year}/{month}/{day}/{granule}/VH.tif

Layout B — SDP polarization-separated:
    {s1_root}/C-SAR/L1/VV/{year}/{month}/{day}/{granule}/*.tif
    {s1_root}/C-SAR/L1/VH/{year}/{month}/{day}/{granule}/*.tif

S2 directory layout
-------------------
    {s2_root}/{year}/{month:02d}/{day:02d}/{granule}/B02.tif, B03.tif, ... SCL.tif

Example config.json
-------------------
{
    "s1_root":      "/data/s1",
    "s2_root":      "/data/s2",
    "startdate":    20240601,
    "n_months":     12,
    "output_dir":   "/output/embeddings_run1",
    "weights_path": "/models/vge2.pt",
    "geojson":      "aoi.geojson",
    "cache_dir":    "/cache/embeddings",
    "tile_px":      512,
    "workers":      2
}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _load_geojson(value):
    """Accept a GeoJSON dict, a JSON string, or a file path."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        p = Path(value)
        if p.exists():
            with open(p) as f:
                return json.load(f)
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            raise ValueError(f"geojson: not a valid JSON string or existing file path: {value!r}")
    raise TypeError(f"geojson must be dict, JSON string, or file path; got {type(value)}")


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print(__doc__)
        sys.exit(0)

    # Load base config from JSON file
    config_path = Path(argv[0])
    if not config_path.exists():
        print(f"ERROR: config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        config = json.load(f)

    # Apply command-line overrides  key=value  (simple types only)
    for arg in argv[1:]:
        if "=" not in arg:
            print(f"WARNING: ignoring argument without '=': {arg!r}", file=sys.stderr)
            continue
        k, v = arg.split("=", 1)
        # Try to parse as JSON (handles int, float, bool, dict, list); fall back to str
        try:
            config[k] = json.loads(v)
        except json.JSONDecodeError:
            config[k] = v

    # Validate required keys
    required = ["s1_root", "s2_root", "startdate", "n_months", "output_dir", "weights_path", "geojson"]
    missing = [k for k in required if k not in config]
    if missing:
        print(f"ERROR: missing required config keys: {missing}", file=sys.stderr)
        sys.exit(1)

    # Resolve geojson (file path → dict)
    config["geojson"] = _load_geojson(config["geojson"])

    # Validate weights file exists
    weights = Path(config["weights_path"])
    if not weights.exists():
        print(f"ERROR: weights_path not found: {weights}", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("Embeddings-SDP pipeline")
    print("=" * 60)
    print(f"  s1_root     : {config['s1_root']}")
    print(f"  s2_root     : {config['s2_root']}")
    print(f"  startdate   : {config['startdate']}")
    print(f"  n_months    : {config['n_months']}")
    print(f"  output_dir  : {config['output_dir']}")
    print(f"  weights     : {config['weights_path']}")
    print("=" * 60)

    from embeddings_pipeline import run_pipeline
    chips_dir = run_pipeline(config)

    print("=" * 60)
    print(f"Pipeline complete. Embedding tiles in: {chips_dir}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
