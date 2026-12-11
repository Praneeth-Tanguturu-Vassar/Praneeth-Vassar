"""
gee/regions.py — Pick random sample tiles inside district polygons.

SOURCE: Copied from agri_embed_finetune/agri_embed/gee/regions.py

For every district, random tile centres are drawn inside its polygon.
A tile is kept when enough of it lies inside the district and it does not
overlap an already chosen tile. Pixels are sampled only inside tile ∩ district,
so each pixel carries a correct district name.

The plan is written to <data_dir>/tile_plan.csv and tile_plan.geojson
(open in QGIS to verify), and is reused on every re-run so extraction is resumable.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")[:40] or "district"


def load_districts(vector: str, column: str, include: Optional[Sequence[str]] = None):
    """Load district polygons from a shapefile, dissolve by district column."""
    import geopandas as gpd
    gdf = gpd.read_file(vector)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326", allow_override=True)
    gdf = gdf.to_crs("EPSG:4326")
    if column not in gdf.columns:
        raise KeyError(f"column '{column}' not in {vector}. Available: {list(gdf.columns)}")
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf["geometry"] = gdf.geometry.buffer(0)        # repair invalid rings
    gdf[column] = gdf[column].astype(str).str.strip()
    gdf = gdf.dissolve(by=column, as_index=False)[[column, "geometry"]]
    if include:
        want = {d.lower() for d in include}
        gdf = gdf[gdf[column].str.lower().isin(want)]
        missing = want - set(gdf[column].str.lower())
        if missing:
            raise ValueError(f"districts not found: {sorted(missing)}")
    return gdf.reset_index(drop=True)


def plan_tiles(gdf, column: str, tiles_per_district: int, tile_deg: float,
               min_overlap: float = 0.6, seed: int = 0, max_tries: int = 20000) -> List[Dict]:
    """
    Draw random non-overlapping tiles inside each district polygon.

    Args:
        gdf                 GeoDataFrame with district polygons
        column              Column name with district names
        tiles_per_district  Target tiles per district
        tile_deg            Tile size in degrees
        min_overlap         Min fraction of tile that must lie inside district
        seed                Random seed
        max_tries           Max random attempts per district

    Returns:
        List of tile dicts: {tile_id, district, bbox, sample_geom}
    """
    from shapely.geometry import Point, box
    from shapely.prepared import prep
    rng  = np.random.default_rng(seed)
    plan = []
    for _, row in gdf.iterrows():
        name, poly = row[column], row.geometry
        pp   = prep(poly)
        lon0, lat0, lon1, lat1 = poly.bounds
        chosen, tries = [], 0
        while len(chosen) < tiles_per_district and tries < max_tries:
            tries += 1
            cx, cy = rng.uniform(lon0, lon1), rng.uniform(lat0, lat1)
            if not pp.contains(Point(cx, cy)):
                continue
            h = tile_deg / 2
            t = box(cx - h, cy - h, cx + h, cy + h)
            if any(t.intersects(c) for c in chosen):
                continue
            inter = t.intersection(poly)
            if inter.area / t.area < min_overlap:
                continue
            chosen.append(t)
            b = t.bounds
            plan.append({
                "tile_id": f"{slug(name)}__x{round(b[0] * 1e4):+08d}_y{round(b[1] * 1e4):+07d}",
                "district": name,
                "bbox": [round(v, 6) for v in b],
                "sample_geom": inter.simplify(tile_deg / 200, preserve_topology=True).__geo_interface__,
            })
        if len(chosen) < tiles_per_district:
            print(f"  note: {name}: only {len(chosen)} tiles fit (small or narrow district)")
    return plan


def save_plan(plan: List[Dict], data_dir: str):
    """Save tile plan to CSV + GeoJSON in data_dir."""
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "tile_plan.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tile_id", "district", "lon0", "lat0", "lon1", "lat1", "sample_geom"])
        for p in plan:
            w.writerow([p["tile_id"], p["district"], *p["bbox"], json.dumps(p["sample_geom"])])
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature",
             "properties": {"tile_id": p["tile_id"], "district": p["district"]},
             "geometry": p["sample_geom"]}
            for p in plan
        ],
    }
    json.dump(fc, open(d / "tile_plan.geojson", "w"))
    print(f"  Plan saved: {d / 'tile_plan.csv'} + tile_plan.geojson")


def load_plan(data_dir: str) -> Optional[List[Dict]]:
    """Load existing tile plan from data_dir. Returns None if not found."""
    f = Path(data_dir) / "tile_plan.csv"
    if not f.exists():
        return None
    out = []
    for r in csv.DictReader(open(f)):
        out.append({
            "tile_id":    r["tile_id"],
            "district":   r["district"],
            "bbox":       [float(r[k]) for k in ("lon0", "lat0", "lon1", "lat1")],
            "sample_geom": json.loads(r["sample_geom"]),
        })
    return out


def plan_summary(plan: List[Dict]) -> str:
    counts: Dict[str, int] = {}
    for p in plan:
        counts[p["district"]] = counts.get(p["district"], 0) + 1
    lines = [f"{len(plan)} tiles in {len(counts)} districts"]
    lines += [f"  {k:35s} {v}" for k, v in sorted(counts.items())]
    return "\n".join(lines)
