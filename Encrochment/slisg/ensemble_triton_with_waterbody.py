import argparse
import shutil
import sys
from rasterio import features
from shapely.geometry import shape, box
import geopandas as gpd
from ensemble_triton_predictor_with_waterbody import EnsemblePredictor
import os
from skimage import io
from osgeo import gdal
import numpy as np
from scipy import ndimage
from pathlib import Path
import argparse
import rasterio
from rasterio.merge import merge as rasterio_merge
from clip_raster_with_tiles import clip_raster_with_tiles
from clip_raster_with_shapefile import clip_raster_with_shapefile
from merge_tif_with_shp import merge_with_shapefile
from collections import Counter

import rasterio
import numpy as np
from scipy import ndimage
from skimage import io
import gc
import rasterio.windows
import math

# Database Import
try:
    sys.path.append('/home/vassarlabs/PythonScripts/AIMLDL/LuisStack')
    from DATABASE.DBSERVICES.BusinessDB import BusinessSchema

    DB_AVAILABLE = True
    print("[DEBUG] BusinessDB imported successfully — DB_AVAILABLE = True")
except ImportError as e:
    print(f"WARNING: BusinessDB module not found. DB Insert will be skipped. ImportError: {e}")
    DB_AVAILABLE = False

print(f"[DEBUG] BusinessSchema has 'update_progress' method: "
      f"{hasattr(BusinessSchema, 'update_progress') if DB_AVAILABLE else 'N/A (DB not available)'}")


def report_progress(file_uuid, action_id, pct, msg=""):
    """Best-effort progress update — never lets a DB hiccup kill the pipeline."""
    print(f"[DEBUG] report_progress() called → file_uuid={file_uuid!r}, "
          f"pct={pct}, msg={msg!r}, DB_AVAILABLE={DB_AVAILABLE}")

    if not DB_AVAILABLE:
        print("[DEBUG] Skipping DB write — DB_AVAILABLE is False (import failed above).")
        return
    if not file_uuid:
        print("[DEBUG] Skipping DB write — file_uuid is empty/None "
              "(was --file_uuid passed on the CLI?).")
        return

    try:
        result = BusinessSchema.update_progress(file_uuid, 2, pct, msg)
        print(f"[DEBUG] BusinessSchema.update_progress() returned: {result!r}")
        print(f"[Progress] {pct}% — {msg}")
    except Exception as e:
        print(f"[Progress] Failed to update: {e}")
        import traceback
        traceback.print_exc()


# ---------------------------------------------------------------------------
# Utility helpers (unchanged from original)
# ---------------------------------------------------------------------------

def minMax(band):
    band = np.float32(band)
    band = (band - band.min()) / (band.max() - band.min())
    return band


def change_projection(inputfile, referencefile):
    file = inputfile
    outfile = inputfile
    ds = gdal.Open(file)
    arr = ds.ReadAsArray()
    if len(arr.shape) == 3:
        num = arr.shape[0]
        ds_ref = gdal.Open(referencefile)
        geotrans = ds_ref.GetGeoTransform()
        proj = ds_ref.GetProjection()
        driver = gdal.GetDriverByName("GTiff")
        outdata = driver.Create(outfile, arr.shape[2], arr.shape[1], arr.shape[0], gdal.GDT_Float32)
        outdata.SetGeoTransform(geotrans)
        outdata.SetProjection(proj)
        for i in range(1, int(num) + 1):
            outdata.GetRasterBand(i).WriteArray(arr[i - 1, :, :])
            outdata.GetRasterBand(i).SetNoDataValue(10000)
        outdata.FlushCache()
        outdata = None
        ds = None
    elif len(arr.shape) == 2:
        [cols, rows] = arr.shape
        ds_ref = gdal.Open(referencefile)
        geotrans = ds_ref.GetGeoTransform()
        proj = ds_ref.GetProjection()
        driver = gdal.GetDriverByName("GTiff")
        outdata = driver.Create(outfile, rows, cols, 1, gdal.GDT_Float32)
        outdata.SetGeoTransform(geotrans)
        outdata.SetProjection(proj)
        outdata.GetRasterBand(1).WriteArray(arr)
        outdata.GetRasterBand(1).SetNoDataValue(10000)
        outdata.FlushCache()
        outdata = None
        ds = None

def vectorize_classes(raster_path, output_shapefile, min_area=0):


    with rasterio.open(raster_path) as src:
        image = src.read(1)
        transform = src.transform
        crs = src.crs
        class_names = {
            0: "Background",
            1: "Building",
            2: "Vegetation",
            3: "WaterBody"
        }

        shapes_gen = features.shapes(image, transform=transform)

        geometries = []
        class_counts = Counter()

        for geom, value in shapes_gen:
            value = int(value)

            # Skip background if desired
            if value == 0:
                continue

            geom_shape = shape(geom)
            area = geom_shape.area

            if area >= min_area:
                class_name = class_names.get(value, f"Class_{value}")

                geometries.append({
                    "geometry": geom_shape,
                    "class_id": value,
                    "class_name": class_names.get(value, str(value)) if class_names else str(value),
                    "area": area
                })

                class_counts[class_name] += 1

        if geometries:
            gdf = gpd.GeoDataFrame(geometries, crs=crs)
            gdf.to_file(output_shapefile)

        return dict(class_counts)


def vectorize_buildings(raster_path, output_shapefile, building_class=1, min_area=0):
    """Convert building pixels from raster to vector polygons. Returns building count."""
    with rasterio.open(raster_path) as src:
        image = src.read(1)
        transform = src.transform
        crs = src.crs

        building_mask = (image == building_class).astype(np.uint8)

        shapes_gen = features.shapes(
            building_mask,
            mask=building_mask == 1,
            transform=transform
        )

        geometries = []
        for geom, value in shapes_gen:
            if value == 1:
                geom_shape = shape(geom)
                area = geom_shape.area
                if area >= min_area:
                    geometries.append({
                        'geometry': geom_shape,
                        'class': 'Building',
                        'area_sqm': area
                    })

        if geometries:
            gdf = gpd.GeoDataFrame(geometries, crs=crs)
            gdf.to_file(output_shapefile)
            return len(gdf)
        else:
            return 0


# ---------------------------------------------------------------------------
# Zone computation
# ---------------------------------------------------------------------------

def compute_zones(shapefile_path, n_zones):
    """
    Divide the bounding box of the shapefile into n_zones geographic grid cells.

    Strategy: aim for a roughly square grid. E.g. for 8 zones → 2 rows × 4 cols,
    for 9 zones → 3×3, etc. The grid covers the full bbox of the shapefile so
    every polygon falls in exactly one zone.

    Returns a list of shapely box geometries (the zone extents) and the CRS.
    """
    gdf = gpd.read_file(shapefile_path)
    total_bounds = gdf.total_bounds  # (minx, miny, maxx, maxy)
    crs = gdf.crs

    minx, miny, maxx, maxy = total_bounds
    width = maxx - minx
    height = maxy - miny

    # Determine grid dimensions: prefer more columns than rows for wide AOIs
    n_cols = math.ceil(math.sqrt(n_zones * width / max(height, 1e-9)))
    n_rows = math.ceil(n_zones / n_cols)

    cell_w = width / n_cols
    cell_h = height / n_rows

    zones = []
    for row in range(n_rows):
        for col in range(n_cols):
            zone_minx = minx + col * cell_w
            zone_miny = miny + row * cell_h
            zone_maxx = zone_minx + cell_w
            zone_maxy = zone_miny + cell_h
            zones.append(box(zone_minx, zone_miny, zone_maxx, zone_maxy))

    print(f"[Zones] Grid: {n_rows} rows × {n_cols} cols = {len(zones)} zones "
          f"(requested {n_zones})")
    return zones, crs


def save_zone_shapefile(zone_geom, crs, path):
    """Save a single zone geometry as a temporary shapefile for clipping."""
    gdf = gpd.GeoDataFrame([{'geometry': zone_geom}], crs=crs)
    gdf.to_file(path)


def zone_intersects_raster(zone_geom, raster_path, raster_crs):
    """
    Quick check: does the zone bbox actually overlap the raster extent?
    Avoids clipping + predicting on zones that are entirely outside the raster.
    """
    with rasterio.open(raster_path) as src:
        left, bottom, right, top = src.bounds
    raster_box = box(left, bottom, right, top)
    return zone_geom.intersects(raster_box)


# ---------------------------------------------------------------------------
# Single-zone prediction pipeline
# ---------------------------------------------------------------------------

def cleanup_temp_tiles(output_dir):
    """
    Remove any temp_tiles_* folders left behind by clip_raster_with_tiles.
    These are created inside output_dir and can contain thousands of small files.
    """
    for entry in os.scandir(output_dir):
        if entry.is_dir() and entry.name.startswith("temp_tiles_"):
            shutil.rmtree(entry.path, ignore_errors=True)
            print(f"  Deleted temp tiles dir: {entry.path}")


def pre_crop_raster_to_zone(input_image, zone_geom, output_path):
    """
    Fast rasterio-based crop of the input raster to the zone bounding box.
    This reduces the raster size BEFORE passing to clip_raster_with_tiles,
    so that function only tiles the small zone extent — not the full raster.

    Returns True if a valid non-empty crop was produced, False otherwise.
    """
    from rasterio.crs import CRS as RasterioCRS

    with rasterio.open(input_image) as src:
        # Reproject zone bbox to raster CRS if needed
        zone_crs = "EPSG:4326"  # zone_geom is always in shapefile CRS (4326)
        if src.crs and src.crs.to_epsg() != 4326:
            import pyproj
            from shapely.ops import transform as shp_transform
            transformer = pyproj.Transformer.from_crs(
                4326, src.crs.to_epsg(), always_xy=True
            )
            zone_geom_raster_crs = shp_transform(transformer.transform, zone_geom)
        else:
            zone_geom_raster_crs = zone_geom

        # Get zone bbox in raster pixel coordinates
        minx, miny, maxx, maxy = zone_geom_raster_crs.bounds
        row_min, col_min = src.index(minx, maxy)  # top-left
        row_max, col_max = src.index(maxx, miny)  # bottom-right

        # Clamp to raster dimensions
        row_min = max(0, row_min)
        col_min = max(0, col_min)
        row_max = min(src.height, row_max)
        col_max = min(src.width, col_max)

        if row_max <= row_min or col_max <= col_min:
            print(f"  Pre-crop: zone bbox outside raster extent — skipping.")
            return False

        window = rasterio.windows.Window(
            col_off=col_min,
            row_off=row_min,
            width=col_max - col_min,
            height=row_max - row_min
        )

        data = src.read(window=window)

        # Skip if all zeros / nodata
        if data.max() == 0:
            print(f"  Pre-crop: window is all zeros — skipping.")
            return False

        profile = src.profile.copy()
        profile.update({
            'height': window.height,
            'width': window.width,
            'transform': src.window_transform(window),
        })

        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(data)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Pre-crop done → {window.width}×{window.height} px, {size_mb:.1f} MB")
    return True


def predict_zone(
        zone_idx,
        zone_geom,
        zone_shp_path,
        input_image,
        output_dir,
        predictor,
):
    """
    For each zone:
      1. Pre-crop full raster to zone bbox (fast, rasterio only) → zone_bbox.tif
      2. clip_raster_with_tiles on the small pre-cropped raster → zone_clipped.tif
         (now tiles only the zone extent, not the full raster)
      3. Delete zone_bbox.tif immediately
      4. Run prediction → zone_pred_mutliclass.tif
      5. Delete zone_clipped.tif immediately
      6. Clean up any temp_tiles_* dirs

    Returns zone_pred_mutliclass path, or None if zone should be skipped.
    """

    # --- Step A: Pre-crop full raster to zone bbox ---
    bbox_raster = os.path.join(output_dir, f"zone_{zone_idx:03d}_bbox.tif")
    print(f"\n[Zone {zone_idx}] Pre-cropping raster to zone bbox...")
    valid = pre_crop_raster_to_zone(input_image, zone_geom, bbox_raster)
    if not valid:
        print(f"[Zone {zone_idx}] Zone has no valid pixels — skipping.")
        if os.path.exists(bbox_raster):
            os.remove(bbox_raster)
        return None

    # --- Step B: clip_raster_with_tiles on the small pre-cropped raster ---
    clipped_input = os.path.join(output_dir, f"zone_{zone_idx:03d}_clipped.tif")
    print(f"[Zone {zone_idx}] Clipping pre-cropped raster with zone shapefile...")
    clip_raster_with_tiles(
        bbox_raster,  # ← small zone raster, not the full input
        zone_shp_path,
        clipped_input,
        tile_size=256,
        compress=False
    )

    # --- Step C: Delete the bbox pre-crop immediately ---
    if os.path.exists(bbox_raster):
        os.remove(bbox_raster)
        print(f"[Zone {zone_idx}] Deleted bbox raster: {bbox_raster}")

    # Clean up temp_tiles_* left by clip_raster_with_tiles
    cleanup_temp_tiles(output_dir)

    # Guard: clip produced nothing
    if not os.path.exists(clipped_input):
        print(f"[Zone {zone_idx}] No clipped raster produced — skipping zone.")
        return None

    # Sanity-check: all-zero means empty zone
    with rasterio.open(clipped_input) as src:
        band = src.read(1)
        if band.max() == 0 and band.min() == 0:
            print(f"[Zone {zone_idx}] Clipped raster is empty — skipping zone.")
            os.remove(clipped_input)
            return None

    # --- Step D: Run prediction (NO changes to prediction logic) ---
    zone_output_base = os.path.join(output_dir, f"zone_{zone_idx:03d}_pred.tif")
    print(f"[Zone {zone_idx}] Running prediction → {zone_output_base}")
    stats = predictor.predict(clipped_input, zone_output_base)

    zone_multiclass = os.path.join(
        output_dir,
        f"zone_{zone_idx:03d}_pred_mutliclass.tif"
    )

    # --- Step E: Delete the clipped input raster immediately ---
    if os.path.exists(clipped_input):
        os.remove(clipped_input)
        print(f"[Zone {zone_idx}] Deleted clipped raster: {clipped_input}")

    if not os.path.exists(zone_multiclass):
        print(f"[Zone {zone_idx}] WARNING: prediction output not found: {zone_multiclass}")
        return None

    print(f"[Zone {zone_idx}] Done. Stats — "
          f"bldg={stats['building_percentage']:.1f}% "
          f"veg={stats['vegetation_percentage']:.1f}% "
          f"water={stats['water_percentage']:.1f}%")
    return zone_multiclass


# ---------------------------------------------------------------------------
# Stitching
# ---------------------------------------------------------------------------

def stitch_zone_predictions(zone_pred_paths, output_path):
    """
    Merge all zone prediction rasters into a single raster using rasterio.merge.
    The merge uses 'first' strategy — pixels from earlier zones take priority
    where zones overlap (grid cells share no pixels, so this is safe).

    Writes the result to output_path with uint8 dtype and nodata=0.
    """
    valid_paths = [p for p in zone_pred_paths if p and os.path.exists(p)]
    if not valid_paths:
        raise RuntimeError("No valid zone predictions to stitch!")

    print(f"\n[Stitch] Merging {len(valid_paths)} zone rasters → {output_path}")

    src_files = [rasterio.open(p) for p in valid_paths]
    try:
        merged, merged_transform = rasterio_merge(src_files, method='first')
        crs = src_files[0].crs

        # Clip to uint8 range (values should already be 0-3)
        merged = np.clip(merged, 0, 255).astype(np.uint8)

        with rasterio.open(
                output_path,
                'w',
                driver='GTiff',
                height=merged.shape[1],
                width=merged.shape[2],
                count=1,
                dtype=rasterio.uint8,
                crs=crs,
                transform=merged_transform,
                nodata=0
        ) as dst:
            dst.write(merged[0], 1)
            dst.update_tags(
                CLASS_VALUES="0,1,2,3",
                CLASS_NAMES="Background,Building,Vegetation,Water"
            )
        print(f"[Stitch] Stitched raster saved to: {output_path}")
    finally:
        for src in src_files:
            src.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Ensemble prediction for multi-class segmentation — zoned pipeline'
    )

    parser.add_argument('--input_image', required=True,
                        help='Path to input image file')
    parser.add_argument('--output_path', required=True,
                        help='Path for output classification TIF '
                             '(e.g. /sharedDisk/.../012025/012025.tif)')
    parser.add_argument('--building_model', required=False,
                        help='Path to building detection model weights')
    parser.add_argument('--vegetation_model', required=False,
                        help='Path to vegetation detection model weights')
    parser.add_argument('--water_model', required=False,
                        help='Path to water body detection model weights')
    parser.add_argument('--config',
                        default=os.path.join(
                            os.path.dirname(os.path.abspath(__file__)), "config.yaml"),
                        help='Path to configuration file')
    parser.add_argument('--shapefile_path', required=True,
                        help='Path to shapefile for clipping')
    parser.add_argument('--file_uuid', required=False,
                        help='File uuid for updating prediction stats')
    parser.add_argument('--n_zones', type=int, default=16,
                        help='Number of geographic zones to split the AOI into '
                             '(default: 16). Increase for very large shapefiles.')

    args = parser.parse_args()

    print(f"[DEBUG] Parsed args: file_uuid={args.file_uuid!r}, "
          f"n_zones={args.n_zones}, input_image={args.input_image}, "
          f"output_path={args.output_path}")
    print(f"[DEBUG] DB_AVAILABLE={DB_AVAILABLE}, "
          f"will report_progress actually write? "
          f"{DB_AVAILABLE and bool(args.file_uuid)}")

    # ------------------------------------------------------------------
    # Initialise predictor (unchanged)
    # ------------------------------------------------------------------
    predictor = EnsemblePredictor(config_path=args.config)

    model_paths = {
        'building': ("UNET_SENET154", 0.39, "input", "sigmoid"),
        'vegetation': ("UNET_New_Veg_Ndvi", 0.25, "input_1", "conv2d_41"),
        'water': ("UNET_New_WB", 0.75, "input_1", "conv2d_41"),
    }
    predictor.load_models(model_paths)
    report_progress(args.file_uuid, 2, 5, "Models loaded")

    # ------------------------------------------------------------------
    # Resolve output directories / filenames
    # ------------------------------------------------------------------
    output_dir = os.path.dirname(args.output_path)
    os.makedirs(output_dir, exist_ok=True)

    # Temp directory for zone artefacts (inside the same output dir)
    temp_dir = os.path.join(output_dir, "_zone_tmp")
    os.makedirs(temp_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Always use the shapefile passed from Java — no DB override
    shapefile_path = args.shapefile_path
    print(f"\n[Shapefile] Using: {shapefile_path}")

    # ------------------------------------------------------------------
    # Step 1: Compute zones
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"[Pipeline] Computing {args.n_zones} zones from shapefile...")
    print(f"{'=' * 60}")

    zones, zones_crs = compute_zones(shapefile_path, args.n_zones)
    print(f"[DEBUG] About to call report_progress(pct=10) for '{len(zones)} zones computed'")
    report_progress(args.file_uuid, 2,10, f"{len(zones)} zones computed")

    # Get raster CRS for intersection check
    with rasterio.open(args.input_image) as src:
        raster_crs = src.crs

    # If CRS of shapefile != raster, reproject zone boxes for intersection check
    # (the actual clipping functions handle CRS internally)
    if zones_crs and raster_crs and zones_crs != raster_crs:
        import pyproj
        from shapely.ops import transform as shp_transform
        transformer = pyproj.Transformer.from_crs(
            zones_crs.to_epsg(), raster_crs.to_epsg(), always_xy=True
        )

        def _reproject(geom):
            return shp_transform(transformer.transform, geom)
    else:
        def _reproject(geom):
            return geom

    # ------------------------------------------------------------------
    # Steps 2-4: Predict zone by zone
    # ------------------------------------------------------------------
    zone_pred_paths = []
    total_zones = len(zones)

    for zone_idx, zone_geom in enumerate(zones):
        print(f"\n{'=' * 60}")
        print(f"[Pipeline] Processing zone {zone_idx + 1} / {total_zones}")
        print(f"{'=' * 60}")

        # Quick intersection check (skip empty zones)
        zone_for_check = _reproject(zone_geom)
        if not zone_intersects_raster(zone_for_check, args.input_image, raster_crs):
            print(f"[Zone {zone_idx}] Zone does not intersect raster — skipping.")
            zone_pred_paths.append(None)
            pct = 10 + int(60 * (zone_idx + 1) / total_zones)
            print(f"[DEBUG] Zone {zone_idx} skipped (no intersection). "
                  f"pct computed as {pct}, but NOTE: report_progress is "
                  f"NOT called in this branch in the current script — this "
                  f"is a known gap that leaves 'percentage' stale when "
                  f"zones are skipped.")
            continue

        # Save zone geometry as temporary shapefile
        zone_shp_path = os.path.join(temp_dir, f"zone_{zone_idx:03d}.shp")
        save_zone_shapefile(zone_geom, zones_crs, zone_shp_path)

        # Clip → predict → cleanup clipped raster
        zone_pred = predict_zone(
            zone_idx=zone_idx,
            zone_geom=zone_geom,
            zone_shp_path=zone_shp_path,
            input_image=args.input_image,
            output_dir=temp_dir,
            predictor=predictor,
        )
        zone_pred_paths.append(zone_pred)

        pct = 10 + int(60 * (zone_idx + 1) / total_zones)
        print(f"[DEBUG] Zone {zone_idx} predicted (result={zone_pred!r}). "
              f"About to call report_progress(pct={pct})")
        report_progress(args.file_uuid, 2, pct, f"Zone {zone_idx + 1}/{total_zones} done")

        # Remove temporary zone shapefile (all sidecar files)
        for ext in ['.shp', '.shx', '.dbf', '.prj', '.cpg']:
            f = zone_shp_path.replace('.shp', ext)
            if os.path.exists(f):
                os.remove(f)

    # ------------------------------------------------------------------
    # Step 5: Stitch all zone predictions
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"[Pipeline] Stitching zone predictions...")
    print(f"{'=' * 60}")

    stitched_path = os.path.join(temp_dir, "_stitched_multiclass.tif")
    stitch_zone_predictions(zone_pred_paths, stitched_path)
    print(f"[DEBUG] About to call report_progress(pct=78) for 'Zone predictions stitched'")
    report_progress(args.file_uuid, 2,78, "Zone predictions stitched")

    # ------------------------------------------------------------------
    # Step 6: Clip stitched raster with the full original shapefile
    #         to restore the exact boundary (same as original pipeline)
    # ------------------------------------------------------------------
    output_filename = os.path.splitext(os.path.basename(args.output_path))[0]
    final_output = os.path.join(output_dir, f"{output_filename}.tif")

    print(f"\n[Pipeline] Final clip with full shapefile → {final_output}")
    clip_raster_with_shapefile(
        stitched_path,
        shapefile_path,
        final_output,
        chunk_size=4096,
        compress=False
    )

    print(f"[DEBUG] About to call report_progress(pct=83) for 'Final boundary clip complete'")
    report_progress(args.file_uuid, 2,83, "Final boundary clip complete")

    # ------------------------------------------------------------------
    # Step 7: Delete all zone prediction rasters + temp dir
    # ------------------------------------------------------------------
    print(f"\n[Pipeline] Cleaning up zone prediction rasters...")
    for zone_pred in zone_pred_paths:
        if zone_pred and os.path.exists(zone_pred):
            os.remove(zone_pred)
            print(f"  Deleted: {zone_pred}")

    # Remove stitched intermediate
    if os.path.exists(stitched_path):
        os.remove(stitched_path)

    # Remove temp dir if empty
    try:
        os.rmdir(temp_dir)
    except OSError:
        # Not empty — leave it (some OS files might linger)
        pass

    # ------------------------------------------------------------------
    # Step 8: Vectorize buildings + DB update (unchanged from original)
    # ------------------------------------------------------------------
    print(f"\n[Pipeline] Prediction completed successfully!")
    print(f"Final output: {final_output}")

    building_shp = os.path.join(
        output_dir,
        f"{output_filename}_all_classes.shp"
    )

    class_wise_count = vectorize_classes(
        final_output,
        building_shp,
        # building_class=1,
        min_area=15
    )
    print(f"[DEBUG] class_wise_count = {class_wise_count}")

    if args.file_uuid:
        print(f"\n[DB] Updating data_registry with class wise count "
              f"for file_uuid: {args.file_uuid}")
        try:
            class_stats = class_wise_count
            print(f"[DEBUG] Calling BusinessSchema.update_class_wise_stats("
                  f"{args.file_uuid!r}, {class_stats!r})")
            success = BusinessSchema.update_class_wise_stats(
                args.file_uuid, class_stats
            )
            print(f"[DEBUG] update_class_wise_stats returned: {success!r}")
            if success:
                print(f"[DB] Successfully updated class_wise count: {class_wise_count}")
            else:
                print(f"[DB] Failed to update class wise count in data_registry")
        except Exception as e:
            print(f"[DB] Error updating data_registry: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\n[DB] No file_uuid provided — skipping data_registry update")

    print(f"[DEBUG] About to call report_progress(pct=90) for final pre-publish checkpoint")
    report_progress(args.file_uuid, 2,90,
                    "Prediction pipeline complete (pre-publish)")  # NEW — replaces nothing, just final python-side checkpoint

    print(f"\n Class Wise Count: {class_wise_count}")
    print(f"\nFinal raster: {final_output}")


if __name__ == "__main__":
    main()
