"""
STANDALONE village pipeline:  download the RGB imagery of a village  ->  YOLO tree detection  ->  save the trees  ->  delete the RGB.
One file: the tile downloader and the YOLO inference are inside it (nothing else to copy next to it).
Needs:  pip install ultralytics geopandas rasterio requests pillow numpy torch torchvision pyproj

You choose WHERE with three shapefiles (state level, each with a name column):
    DISTRICT_SHP   district names          SELECT_DISTRICTS   (required: stops a run from covering the whole state)
    MANDAL_SHP     mandal / block names    SELECT_MANDALS     (empty = every mandal of the chosen district(s))
    VILLAGE_SHP    village names           SELECT_VILLAGES    (empty = every village of the chosen mandal(s))
Mandals are taken from the districts you picked, and villages from the mandals you picked, by location, so the same
village name in another district is never mixed in. Names are matched ignoring case, spaces and punctuation.

For every selected village:
  1. the imagery is downloaded (same tile grid as download_tiles_from_shapefile.py: zoom 20, 0.149 m per pixel;
     a village over 100 ha is cut into 2 km tiles),
  2. YOLO runs on it, keeping only the trees inside the village outline,
  3. the RGB tile is deleted (DELETE_RGB), only the trees are kept as a shapefile:  <OUT_DIR>/<District>_<Mandal>_<Village>_trees.shp
While the GPU works on one tile, the next one is already downloading (PREFETCH).

Resumable: a village that is finished is skipped without downloading; a tile that is done is not repeated. Run the same
command again after an interruption (Ctrl+C is safe). OUT_DIR/summary.csv lists trees and time per village.
All trees are class "Tree": the model is one-class, it finds trees but does not say which crop.

First steps:  LIST = "districts" (prints the district names), then "mandals", then "villages"; then DRY_RUN = True
(prints the number of tiles and the disk needed, downloads nothing); then LIMIT_VILLAGES = 1 to try one village.
The imagery is fetched from the internet, so the machine running this needs access to the tile server.

Edit the SETTINGS block, then run:   python -u yolo_village_pipeline_standalone.py
"""
import argparse
import concurrent.futures
import csv
import difflib
import gc
import io
import itertools
import math
import os
import re
import sys
import time
import warnings

# conda's old proj.db can clash with rasterio's: point GDAL/PROJ at pyproj's data dir BEFORE rasterio is imported
try:
    import pyproj
    os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"] = pyproj.datadir.get_data_dir()
except Exception:
    pass

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import torch
from PIL import Image
from rasterio.transform import from_origin
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from requests.adapters import HTTPAdapter
from shapely.geometry import Polygon
from shapely.geometry import box as sbox
from torchvision.ops import nms
from ultralytics import YOLO

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

# ---------------------------------------------------------------- SETTINGS: EDIT THESE
VILLAGE_SHP = "/media/vassarml/HDD/TREE_DETECTION/28_district_mandal_village_boundary_shapefile/AP_Village/AP_Village.shp"       # state shapefile with the village names (if it also has district + mandal columns, this is all you need)
DISTRICT_SHP = None                            # optional separate district layer; None = use the district column of VILLAGE_SHP
MANDAL_SHP = None                              # optional separate mandal layer;   None = use the mandal / block column of VILLAGE_SHP
DISTRICT_FIELD = None                          # name column of each layer; None = auto-detect (set it if it picks the wrong one)
MANDAL_FIELD = None
VILLAGE_FIELD = None

SELECT_DISTRICTS = ["Eluru"]                          # e.g. ["Srikakulam"]   (required)
SELECT_MANDALS = ["Pedavegi"]                            # e.g. ["Sompeta"]      ([] = all mandals of the districts)
SELECT_VILLAGES = ["RAMASINGAVARAM"]                           # e.g. ["Bhavanapadu"]  ([] = all villages of the mandals)
LIST = None                                    # "districts" | "mandals" | "villages": print the names in scope and stop

WEIGHTS = "/media/vassarml/HDD/TREE_DETECTION/yolo_runs_dec_5/tree_coconut_palm_goalpara_dec5/weights/best.pt"                   # the retrained YOLO weights
OUT_DIR = "/media/vassarml/HDD/TREE_DETECTION/yolo_eluru_dec5_2"             # final tree files, summary.csv, temporary work files
SCRATCH_DIR = None                             # where RGB tiles live until inference is done; None = <OUT_DIR>/_scratch (use a fast local disk)
SAVE_FORMAT = "shp"                            # "shp" (default: .shp + .shx/.dbf/.prj) or "geojson"
OUTPUT_CRS = None                              # e.g. "EPSG:4326" to reproject the result; None = keep the imagery CRS (EPSG:3857)

DELETE_RGB = False                              # delete each RGB tile right after its inference
PREFETCH = 1                                   # tiles downloaded ahead while the GPU works (each one takes disk space)
DRY_RUN = False                                # True = print villages / tiles / disk needed, download nothing
LIMIT_VILLAGES = 0                             # > 0 = only the first N villages (a trial)

# download (same meaning as in download_tiles_from_shapefile.py)
SOURCE = "Satellite"
ZOOM = 20
RES = 0.14928
DL_THREADS = 32                                # lower to 16 if you get 429 / time-out errors
DL_JPEG = False                                # True = JPEG-in-GeoTIFF, about 8x smaller and faster to write
RETRIES = 3

# inference (same meaning as in infer_yolo_trees.py; TILE must equal the IMGSZ you trained at)
TILE = 640
OVERLAP = 0.4
CONF = 0.25
TILE_NMS_IOU = 0.5
MERGE_IOU = 0.35
EDGE_BUFFER = 40
SHRINK = 0.0
BATCH = 8
MAX_DET = 3000
AUGMENT = False
HALF = True
DEVICE = None
# ------------------------------------------------------------------------------------


# ---------------------------------------------------------------- constants of the tile downloader
TILE_URLS = {
    "SATELLITE": "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
    "HYBRID": "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
    "ROADMAP": "https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
    "TERRAIN": "https://mt1.google.com/vt/lyrs=p&x={x}&y={y}&z={z}",
    "OPENSTREETMAP": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
}

EARTH_R = 6378137.0

TS = 256

WKT_3857 = (
    'PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Mercator_1SP"],'
    'PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],'
    'PARAMETER["false_northing",0],UNIT["metre",1],AXIS["Easting",EAST],AXIS["Northing",NORTH],'
    'EXTENSION["PROJ4","+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=m '
    '+nadgrids=@null +wktext +no_defs"]]'
)


# ================================================================= tile downloader (from download_tiles_from_shapefile.py)
def clean_name(name):
    return re.sub(r"[()\s.\-/\\]+", "", str(name)) or "AOI"


def union_all(gdf):
    return gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.geometry.unary_union


def tile_is_ok(path):
    """True when the file exists and a small window reads back (cheap resume check)."""
    if not os.path.exists(path):
        return False
    try:
        with rasterio.open(path) as s:
            if s.width <= 0 or s.height <= 0 or s.count < 3:
                return False
            s.read(1, window=Window(s.width // 2, s.height // 2, min(64, s.width // 2), min(64, s.height // 2)))
        return True
    except Exception:
        return False


def overlap_grid(bounds, size, frac):
    xmin, ymin, xmax, ymax = bounds
    o = size * frac
    cols = list(np.arange(xmin, xmax + size + o, size))
    rows = list(np.arange(ymin, ymax + size + o, size))
    polys = [Polygon([(x - o / 2, y - o / 2), (x + size + o / 2, y - o / 2),
                      (x + size + o / 2, y + size + o / 2), (x - o / 2, y + size + o / 2)])
             for x in cols[:-1] for y in rows[:-1]]
    return gpd.GeoDataFrame({"geometry": polys}, crs="EPSG:3857")


def build_jobs(a, gdf):
    jobs = []
    for aoi, g in sorted(gdf.groupby("aoi_name"), key=lambda kv: kv[0]):
        area_ha = g.geometry.area.sum() / 10000
        folder = os.path.join(a.out, aoi)
        if area_ha > a.large_aoi_ha:
            geom = union_all(g)
            grid = overlap_grid(list(g.total_bounds), a.grid, a.overlap)
            grid = grid[grid.geometry.intersects(geom)].to_crs(4326)
            for n, row in enumerate(grid.itertuples(), start=1):
                jobs.append({"aoi": aoi, "bbox": list(row.geometry.bounds), "ha": area_ha,
                             "final": os.path.join(folder, f"{aoi}_{n}_{a.zoom}_{a.res}m.tif")})
        else:
            jobs.append({"aoi": aoi, "bbox": list(g.to_crs(4326).total_bounds), "ha": area_ha,
                         "final": os.path.join(folder, f"{aoi}_{a.zoom}_{a.res}m.tif")})
    return jobs


def make_session(threads):
    s = requests.Session()
    ad = HTTPAdapter(pool_connections=threads, pool_maxsize=threads * 2)
    s.mount("https://", ad)
    s.mount("http://", ad)
    s.headers.update({"Accept": "*/*", "Accept-Encoding": "gzip, deflate",
                      "User-Agent": "Mozilla/5.0 (Windows NT 10.0; rv:91.0) Firefox/91.0"})
    return s


def url_template(source):
    if source.upper() in TILE_URLS:
        return TILE_URLS[source.upper()]
    if source.startswith("http"):
        return source
    sys.exit(f"ERROR: unknown --source '{source}'")


def deg2num(lat, lon, zoom):
    n = 2 ** zoom
    lat_r = math.radians(lat)
    return (lon + 180) / 360 * n, (1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2 * n


def to3857(lat, lon):
    return math.radians(lon) * EARTH_R, math.log(math.tan(math.radians(45 + lat / 2.0))) * EARTH_R


def fetch_piece(session, url, retries=5):
    """One 256x256 piece -> RGB array, None when there is no imagery (404), raises after repeated failures."""
    last = None
    for k in range(retries):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 404 or not r.content:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            with Image.open(io.BytesIO(r.content)) as im:
                return np.asarray(im.convert("RGB"))
        except Exception as e:
            last = e
            time.sleep(min(0.5 * 2 ** k, 8))
    raise RuntimeError(f"piece failed: {url} ({last})")


def fetch_mosaic(session, template, bbox, zoom, threads):
    west, south, east, north = bbox
    x0, y0 = deg2num(south, west, zoom)
    x1, y1 = deg2num(north, east, zoom)
    x0, x1 = sorted([x0, x1])
    y0, y1 = sorted([y0, y1])
    tx0, ty0, tx1, ty1 = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    corners = list(itertools.product(range(tx0, tx1), range(ty0, ty1)))
    big = np.zeros(((ty1 - ty0) * TS, (tx1 - tx0) * TS, 3), dtype=np.uint8)
    done, step = 0, max(1, len(corners) // 10)
    with concurrent.futures.ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(fetch_piece, session, template.format(z=zoom, x=x, y=y)): (x, y) for x, y in corners}
        try:
            for fut in concurrent.futures.as_completed(futs):
                x, y = futs[fut]
                arr = fut.result()
                if arr is not None:
                    h, w = arr.shape[:2]
                    big[(y - ty0) * TS:(y - ty0) * TS + h, (x - tx0) * TS:(x - tx0) * TS + w] = arr
                done += 1
                if done % step == 0 or done == len(corners):
                    print(f"  pieces {done}/{len(corners)}", flush=True)
        except BaseException:
            for f in futs:
                f.cancel()
            raise
    cx, cy = round(TS * (x0 - tx0)), round(TS * (y0 - ty0))
    cw, ch = round(TS * (x1 - x0)), round(TS * (y1 - y0))
    img = big[cy:cy + ch, cx:cx + cw]
    xp0, yp0 = to3857(south, west)
    xp1, yp1 = to3857(north, east)
    transform = from_origin(min(xp0, xp1), max(yp0, yp1), abs(xp1 - xp0) / cw, abs(yp1 - yp0) / ch)
    return img, transform


def download_once(a, session, template, bbox, final):
    part = final + ".part"
    try:
        if os.path.exists(part):
            os.remove(part)
        t0 = time.time()
        img, transform = fetch_mosaic(session, template, bbox, a.zoom, a.threads)
        h, w = img.shape[:2]
        print(f"  downloaded in {time.time() - t0:.1f}s", flush=True)
        s = img[::32, ::32]
        if h <= 0 or w <= 0 or s.min() == s.max():
            raise RuntimeError("empty / constant image (no imagery for this area?)")

        tw, th = max(1, int(round(w * transform.a / a.res))), max(1, int(round(h * abs(transform.e) / a.res)))
        if abs(tw - w) > max(2, 0.001 * w) or abs(th - h) > max(2, 0.001 * h):   # skip a needless lossy pass
            img = np.asarray(Image.fromarray(img).resize((tw, th), Image.BILINEAR))
            transform = transform * transform.scale(w / tw, h / th)
            h, w = th, tw

        prof = dict(driver="GTiff", height=h, width=w, count=3, dtype="uint8", crs="EPSG:3857", transform=transform,
                    tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER", NUM_THREADS="ALL_CPUS")
        if a.jpeg:
            prof.update(compress="JPEG", photometric="YCBCR", jpeg_quality=a.jpeg_quality)
        elif a.codec == "ZSTD":
            prof.update(compress="ZSTD", predictor=2, zstd_level=9)
        else:
            prof.update(compress="DEFLATE", predictor=2, zlevel=6)
        try:
            from rasterio.crs import CRS
            CRS.from_epsg(3857)
        except Exception:
            prof["crs"] = WKT_3857

        os.makedirs(os.path.dirname(final), exist_ok=True)
        with rasterio.open(part, "w", **prof) as dst:
            dst.update_tags(ZOOM_LEVEL=str(a.zoom), RESOLUTION_M=str(a.res))
            for r in range(0, h, 512):
                rows = min(512, h - r)
                dst.write(np.moveaxis(img[r:r + rows], 2, 0), window=Window(0, r, w, rows))
        del img
        with rasterio.open(part) as chk:
            if (chk.width, chk.height, chk.count) != (w, h, 3):
                raise RuntimeError("written raster has the wrong shape")
        os.replace(part, final)
        return os.path.getsize(final), f"{w}x{h}"
    finally:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass


# ================================================================= YOLO inference on one image (from infer_yolo_trees.py)
def starts(n, tile, step):
    s = list(range(0, max(n - tile, 0) + 1, step))
    if s[-1] + tile < n:
        s.append(n - tile)        # do not skip the right / bottom edge strip
    return s


def read_tile(src, i, j):
    """RGB uint8 (TILE, TILE, 3) for the window at row i, col j (zero-padded if the image is smaller)."""
    h, w = min(TILE, src.height - i), min(TILE, src.width - j)
    a = src.read(window=Window(j, i, w, h))
    if a.shape[0] > 3:
        a = a[:3]
    elif a.shape[0] < 3:
        a = np.concatenate([a, np.zeros((3 - a.shape[0],) + a.shape[1:], a.dtype)], 0)
    if a.dtype != np.uint8:
        m = float(a.max())
        a = (a.astype(np.float32) * (255.0 / m)).astype(np.uint8) if m > 0 else a.astype(np.uint8)
    out = np.zeros((TILE, TILE, 3), np.uint8)
    out[:h, :w] = np.transpose(a, (1, 2, 0))
    return out


def detect_image(model, path, out_path, aoi, device, half):
    t0 = time.time()
    with rasterio.open(path) as src:
        aoi_geom = None
        if aoi is not None:
            g = aoi.to_crs(src.crs)
            aoi_geom = g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union
        step = max(int(TILE * (1 - OVERLAP)), 1)
        rows, cols = starts(src.height, TILE, step), starts(src.width, TILE, step)

        jobs = []                                       # (row, col) of every tile worth running
        for i in rows:
            for j in cols:
                if aoi_geom is not None:
                    t = win_transform(Window(j, i, TILE, TILE), src.transform)
                    x0, y0 = t * (0, 0)
                    x1, y1 = t * (TILE, TILE)
                    if not aoi_geom.intersects(sbox(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))):
                        continue
                jobs.append((i, j))
        print(f"{os.path.basename(path)}: {src.width}x{src.height} px, {len(jobs)} tiles to run", flush=True)

        dets = []                                       # (x0, y0, x1, y1, score) in map coordinates
        for b in range(0, len(jobs), BATCH):
            chunk = jobs[b:b + BATCH]
            tiles = [read_tile(src, i, j) for i, j in chunk]
            keep = [k for k, t in enumerate(tiles) if (t.sum(2) == 0).mean() < 0.95]   # skip empty / nodata tiles
            if not keep:
                continue
            results = model.predict([tiles[k] for k in keep], conf=CONF, iou=TILE_NMS_IOU, imgsz=TILE, device=device,
                                    half=half, augment=AUGMENT, max_det=MAX_DET, verbose=False)
            for k, r in zip(keep, results):
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                i, j = chunk[k]
                t = win_transform(Window(j, i, TILE, TILE), src.transform)
                xyxy, sc = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
                for (bx0, by0, bx1, by1), s in zip(xyxy, sc):
                    if EDGE_BUFFER:                     # ignore the buffer on sides that are the image border itself
                        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                        if ((j > 0 and cx < EDGE_BUFFER) or (j + TILE < src.width and cx > TILE - EDGE_BUFFER) or
                                (i > 0 and cy < EDGE_BUFFER) or (i + TILE < src.height and cy > TILE - EDGE_BUFFER)):
                            continue
                    wx0, wy0 = t * (bx0, by0)
                    wx1, wy1 = t * (bx1, by1)
                    dets.append((min(wx0, wx1), min(wy0, wy1), max(wx0, wx1), max(wy0, wy1), float(s)))
            if (b // BATCH) % 25 == 0:
                print(f"  {min(b + BATCH, len(jobs))}/{len(jobs)} tiles, {len(dets)} raw detections", flush=True)

        n_raw = len(dets)
        if dets:                                        # merge the same tree seen in overlapping tiles
            arr = np.array(dets, dtype=np.float64)
            keep = nms(torch.tensor(arr[:, :4], dtype=torch.float32), torch.tensor(arr[:, 4], dtype=torch.float32), MERGE_IOU)
            arr = arr[keep.numpy()]
        else:
            arr = np.zeros((0, 5))
        geoms, scores = [], []
        for x0, y0, x1, y1, s in arr:
            if SHRINK:
                w, h, cx, cy = (x1 - x0) * (1 - SHRINK), (y1 - y0) * (1 - SHRINK), (x0 + x1) / 2, (y0 + y1) / 2
                x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            g = sbox(x0, y0, x1, y1)
            if aoi_geom is not None and not aoi_geom.contains(g.centroid):
                continue
            geoms.append(g)
            scores.append(s)
        gdf = gpd.GeoDataFrame({"class": ["Tree"] * len(geoms), "score": scores}, geometry=geoms, crs=src.crs)

    if gdf.empty:
        print(f"{os.path.basename(path)}: no trees found (try a lower CONF); nothing written", flush=True)
    else:
        gdf.to_file(out_path, driver="GeoJSON")      # temporary per-tile file; the final format is applied per village
        print(f"{os.path.basename(path)}: {n_raw} raw -> {len(gdf)} trees after merging, {time.time() - t0:.0f} s -> {out_path}", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ================================================================= village selection + pipeline
MANDAL_PATTERNS = [r"^block_name$", r"mandal.*nam", r"^mandal$", r"block.*nam", r"block", r"mandal|mndl|mand"]
DISTRICT_PATTERNS = [r"^district_n", r"dist.*nam", r"^district$", r"district|dist"]
VILLAGE_PATTERNS = [r"^village_na", r"village.*nam", r"^village$", r"vill"]
SKIP_COLS = re.compile(r"uu|uid|code|_id$|^id$|cod$", re.I)       # id / code columns are not names


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def pick_field(gdf, override, patterns, what):
    if override:
        if override not in gdf.columns:
            sys.exit(f"ERROR: {what} field '{override}' not in the file. Columns: {list(gdf.columns)}")
        return override
    cols = [c for c in gdf.columns if c != "geometry" and not SKIP_COLS.search(c)]
    for p in patterns:
        for c in cols:
            if re.search(p, c, re.I):
                return c
    sys.exit(f"ERROR: could not find the {what} name column. Set {what.upper()}_FIELD. Columns: {list(gdf.columns)}")


def read_layer(path, what):
    if not path or "/path/to" in path or not os.path.exists(path):
        sys.exit(f"ERROR: {what} shapefile not found: {path}")
    g = gpd.read_file(path)
    if g.crs is None:
        sys.exit(f"ERROR: {path} has no CRS")
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    g["geometry"] = g.geometry.buffer(0)                                   # repair invalid rings
    return g.to_crs(4326).reset_index(drop=True)


def match_names(series, wanted, what):
    key = {norm(v): v for v in series.dropna().unique()}
    hit = []
    for w in wanted:
        if norm(w) in key:
            hit.append(key[norm(w)])
        else:
            sug = [key[k] for k in difflib.get_close_matches(norm(w), list(key), n=5, cutoff=0.6)]
            sys.exit(f"ERROR: {what} '{w}' not found. Closest names: {sug or 'none'}  (set LIST to see all names)")
    return hit


def union(geoms):
    return geoms.union_all() if hasattr(geoms, "union_all") else geoms.unary_union


def select_areas_from_village_layer():
    """Village layer only: district / mandal / village names are columns of the same file (no spatial join needed)."""
    vill = read_layer(VILLAGE_SHP, "village")
    fd = pick_field(vill, DISTRICT_FIELD, DISTRICT_PATTERNS, "district")
    fm = pick_field(vill, MANDAL_FIELD, MANDAL_PATTERNS, "mandal")
    fv = pick_field(vill, VILLAGE_FIELD, VILLAGE_PATTERNS, "village")
    print(f"name columns (all from the village file): district '{fd}', mandal '{fm}', village '{fv}'")
    if LIST == "districts":
        print("\n".join(sorted(map(str, vill[fd].dropna().unique()))))
        raise SystemExit(0)
    if not SELECT_DISTRICTS:
        sys.exit("ERROR: set SELECT_DISTRICTS (use LIST = 'districts' to see the names)")
    v_in = vill[vill[fd].isin(match_names(vill[fd], SELECT_DISTRICTS, "district"))]
    if LIST == "mandals":
        print("\n".join(sorted(map(str, v_in[fm].dropna().unique()))))
        raise SystemExit(0)
    if SELECT_MANDALS:
        v_in = v_in[v_in[fm].isin(match_names(v_in[fm], SELECT_MANDALS, "mandal"))]
    if LIST == "villages":
        print("\n".join(sorted(map(str, v_in[fv].dropna().unique()))))
        raise SystemExit(0)
    v_sel = v_in[v_in[fv].isin(match_names(v_in[fv], SELECT_VILLAGES, "village"))].copy() if SELECT_VILLAGES else v_in.copy()
    if v_sel.empty:
        sys.exit("ERROR: no villages found for this selection")
    v_sel["district"], v_sel["mandal"], v_sel["village"] = v_sel[fd].astype(str), v_sel[fm].astype(str), v_sel[fv].astype(str)
    names, seen = [], {}
    for d, m, v in zip(v_sel["district"], v_sel["mandal"], v_sel["village"]):
        n = clean_name(f"{d}_{m}_{v}")
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    v_sel["aoi_name"] = names
    out = v_sel[["aoi_name", "district", "mandal", "village", "geometry"]].to_crs(3857).reset_index(drop=True)
    if LIMIT_VILLAGES:
        out = out.iloc[:LIMIT_VILLAGES].copy()
    return out


def _given(p):
    return bool(p) and "/path/to" not in str(p)


def select_areas():
    if not (_given(DISTRICT_SHP) and _given(MANDAL_SHP)):
        return select_areas_from_village_layer()
    dist, mand, vill = read_layer(DISTRICT_SHP, "district"), read_layer(MANDAL_SHP, "mandal"), read_layer(VILLAGE_SHP, "village")
    fd = pick_field(dist, DISTRICT_FIELD, DISTRICT_PATTERNS, "district")
    fm = pick_field(mand, MANDAL_FIELD, MANDAL_PATTERNS, "mandal")
    fv = pick_field(vill, VILLAGE_FIELD, VILLAGE_PATTERNS, "village")
    print(f"name columns: district '{fd}', mandal '{fm}', village '{fv}'")

    if LIST == "districts":
        print("\n".join(sorted(map(str, dist[fd].dropna().unique()))))
        raise SystemExit(0)
    if not SELECT_DISTRICTS:
        sys.exit("ERROR: set SELECT_DISTRICTS (use LIST = 'districts' to see the names)")

    d_sel = dist[dist[fd].isin(match_names(dist[fd], SELECT_DISTRICTS, "district"))]
    d_union = union(d_sel.geometry)
    m_in = mand[mand.geometry.representative_point().within(d_union)]
    if LIST == "mandals":
        print("\n".join(sorted(map(str, m_in[fm].dropna().unique()))))
        raise SystemExit(0)
    m_sel = m_in[m_in[fm].isin(match_names(m_in[fm], SELECT_MANDALS, "mandal"))] if SELECT_MANDALS else m_in
    m_union = union(m_sel.geometry)
    v_in = vill[vill.geometry.representative_point().within(m_union)].copy()
    if LIST == "villages":
        print("\n".join(sorted(map(str, v_in[fv].dropna().unique()))))
        raise SystemExit(0)
    v_sel = v_in[v_in[fv].isin(match_names(v_in[fv], SELECT_VILLAGES, "village"))].copy() if SELECT_VILLAGES else v_in
    if v_sel.empty:
        sys.exit("ERROR: no villages found for this selection")

    pts = v_sel.geometry.representative_point()                           # which mandal / district each village is in
    v_sel["mandal"], v_sel["district"] = "", ""
    for _, r in m_sel.iterrows():
        v_sel.loc[pts.within(r.geometry), "mandal"] = str(r[fm])
    for _, r in d_sel.iterrows():
        v_sel.loc[pts.within(r.geometry), "district"] = str(r[fd])
    v_sel["village"] = v_sel[fv].astype(str)
    names, seen = [], {}
    for d, m, v in zip(v_sel["district"], v_sel["mandal"], v_sel["village"]):
        n = clean_name(f"{d}_{m}_{v}")
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")          # two villages with one name stay distinct
    v_sel["aoi_name"] = names
    out = v_sel[["aoi_name", "district", "mandal", "village", "geometry"]].to_crs(3857).reset_index(drop=True)
    if LIMIT_VILLAGES:
        out = out.iloc[:LIMIT_VILLAGES].copy()
    return out


def merge_trees(parts):
    """Same tree seen in two neighbouring tiles of one village -> keep the more confident box."""
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    if len(g) > 1:
        b = g.geometry.bounds.values
        keep = nms(torch.tensor(b, dtype=torch.float32), torch.tensor(g["score"].values, dtype=torch.float32), MERGE_IOU)
        g = g.iloc[sorted(keep.tolist())].reset_index(drop=True)
    return g


def main():
    for p, w in ((WEIGHTS, "WEIGHTS"),):
        if LIST is None and not DRY_RUN and (not os.path.exists(p) or "/path/to" in p):
            sys.exit(f"ERROR: {w} not found: {p}")
    villages = select_areas()
    a = argparse.Namespace(out=SCRATCH_DIR or os.path.join(OUT_DIR, "_scratch"), zoom=ZOOM, res=RES, source=SOURCE, grid=2000.0,
                           overlap=0.01, large_aoi_ha=100.0, threads=DL_THREADS, jpeg=DL_JPEG, jpeg_quality=95,
                           codec="DEFLATE", retries=RETRIES)
    work = os.path.join(OUT_DIR, "_work")
    done_dir = os.path.join(OUT_DIR, "_done")
    ext = "shp" if SAVE_FORMAT == "shp" else "geojson"

    jobs = build_jobs(a, villages)
    by_village = {}
    for j in jobs:
        by_village.setdefault(j["aoi"], []).append(j)
    vrow = {r.aoi_name: r for r in villages.itertuples()}
    todo = [v for v in villages["aoi_name"] if not os.path.exists(os.path.join(done_dir, f"{v}.txt"))]

    n_tiles = sum(len(by_village[v]) for v in todo)
    big = max((len(by_village[v]) for v in by_village), default=0)
    print("=" * 70)
    print(f"{len(villages)} village(s) selected, {len(villages) - len(todo)} already done, {len(todo)} to run, {n_tiles} tile(s)")
    print(f"zoom {ZOOM}, {RES} m/px; about 0.3-0.5 GB on disk per 2 km tile while it waits for inference "
          f"(PREFETCH {PREFETCH}: up to {PREFETCH + 1} tiles at once); largest village: {big} tile(s)")
    print("=" * 70)
    if DRY_RUN:
        for v in todo[:50]:
            r = vrow[v]
            print(f"  {v:<55} {len(by_village[v]):>3} tile(s)  ({r.district} / {r.mandal} / {r.village})")
        if len(todo) > 50:
            print(f"  ... and {len(todo) - 50} more")
        print("\ndry run: nothing downloaded")
        return

    for d in (OUT_DIR, work, done_dir, a.out):
        os.makedirs(d, exist_ok=True)
    pending = []
    for v in todo:
        for j in by_village[v]:
            stem = os.path.splitext(os.path.basename(j["final"]))[0]
            if not os.path.exists(os.path.join(work, stem + ".done")):
                pending.append(j)

    device = DEVICE if DEVICE is not None else (0 if torch.cuda.is_available() else "cpu")
    half = HALF and torch.cuda.is_available()
    model = YOLO(WEIGHTS)
    session = make_session(DL_THREADS)
    template = url_template(SOURCE)

    def fetch(job):
        if tile_is_ok(job["final"]):
            return None
        err = None
        for attempt in range(1, RETRIES + 1):
            try:
                download_once(a, session, template, job["bbox"], job["final"])
                return None
            except Exception as e:
                err = e
                if attempt < RETRIES:
                    time.sleep(20 * attempt)
        return err

    def finish_village(v, started):
        parts = []
        for j in by_village[v]:
            stem = os.path.splitext(os.path.basename(j["final"]))[0]
            f = os.path.join(work, stem + "_trees.geojson")
            if os.path.exists(f):
                parts.append(gpd.read_file(f))
        n = 0
        if parts:
            g = merge_trees(parts)
            if OUTPUT_CRS:
                g = g.to_crs(OUTPUT_CRS)
            n = len(g)
            if n:
                g.to_file(os.path.join(OUT_DIR, f"{v}_trees.{ext}"), driver="ESRI Shapefile" if ext == "shp" else "GeoJSON")
        for j in by_village[v]:
            stem = os.path.splitext(os.path.basename(j["final"]))[0]
            for suffix in ("_trees.geojson", ".done"):
                if os.path.exists(os.path.join(work, stem + suffix)):
                    os.remove(os.path.join(work, stem + suffix))
        secs = round(time.time() - started[v])
        r = vrow[v]
        with open(os.path.join(done_dir, f"{v}.txt"), "w") as f:
            f.write(f"{n}\n")
        new = not os.path.exists(os.path.join(OUT_DIR, "summary.csv"))
        with open(os.path.join(OUT_DIR, "summary.csv"), "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["village_file", "district", "mandal", "village", "tiles", "trees", "seconds"])
            w.writerow([v, r.district, r.mandal, r.village, len(by_village[v]), n, secs])
        print(f"  VILLAGE DONE {v}: {n} trees, {len(by_village[v])} tile(s), {secs} s", flush=True)

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)             # one download at a time, ahead of the GPU
    futs, failed, started = {}, [], {}
    try:
        for i, job in enumerate(pending):
            for k in range(i, min(i + PREFETCH + 1, len(pending))):
                if k not in futs:
                    futs[k] = ex.submit(fetch, pending[k])
            v = job["aoi"]
            started.setdefault(v, time.time())
            tif = job["final"]
            stem = os.path.splitext(os.path.basename(tif))[0]
            print(f"[{i + 1}/{len(pending)}] {os.path.basename(tif)}", flush=True)
            err = futs.pop(i).result()
            if err is not None:
                print(f"  DOWNLOAD FAILED: {err}", flush=True)
                failed.append(tif)
                continue
            try:
                g = villages[villages["aoi_name"] == v]
                detect_image(model, tif, os.path.join(work, stem + "_trees.geojson"), g, device, half)
                open(os.path.join(work, stem + ".done"), "w").close()
            except Exception as e:
                print(f"  INFERENCE FAILED: {e}  (the RGB tile is kept so a re-run can retry it)", flush=True)
                failed.append(tif)
                continue
            if DELETE_RGB and os.path.exists(tif):
                os.remove(tif)
            if all(os.path.exists(os.path.join(work, os.path.splitext(os.path.basename(x["final"]))[0] + ".done"))
                   for x in by_village[v]):
                finish_village(v, started)
    except KeyboardInterrupt:
        print("\nInterrupted. Finished villages and tiles are kept; run the same command again to continue.")
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    print("\n" + "=" * 70)
    left = [v for v in todo if not os.path.exists(os.path.join(done_dir, f"{v}.txt"))]
    print(f"villages finished: {len(todo) - len(left)} / {len(todo)} | failed tiles: {len(failed)}")
    for f in failed:
        print("  FAILED:", f)
    if left:
        print("Run the same command again to continue / retry.")
    print("=" * 70)


if __name__ == "__main__":
    main()

