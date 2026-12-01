import rasterio
from rasterio.mask import mask
import geopandas as gpd
from shapely.geometry import mapping, box
import os
from tqdm import tqdm
import numpy as np
from rasterio.warp import calculate_default_transform, reproject
from rasterio.windows import Window
from rasterio.merge import merge
from rasterio.features import geometry_mask
import warnings
import tempfile
import shutil
from itertools import islice
import gc
import math

warnings.filterwarnings('ignore')

def create_tile_geometry(x_min, y_min, tile_size, transform):
    """Create a geometry for a tile given its corner coordinates"""
    x_max = x_min + (tile_size * transform[0])
    y_max = y_min + (tile_size * transform[4])
    return box(x_min, y_min, x_max, y_max)

def tile_intersects_shapefile(tile_geometry, gdf):
    """Check if a tile intersects with any polygon in the shapefile"""
    return any(gdf.geometry.intersects(tile_geometry))

def get_raster_bounds(raster_path):
    """Get the bounds of a raster file"""
    with rasterio.open(raster_path) as src:
        return src.bounds
# [Previous imports remain the same...]

def merge_two_rasters(path1, path2, output_path, meta):
    """Merge two raster files into one"""
    try:
        with rasterio.open(path1) as src1, rasterio.open(path2) as src2:
            mosaic, transform = merge([src1, src2])
            
            meta.update({
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": transform
            })
            
            with rasterio.open(output_path, 'w', **meta) as dst:
                dst.write(mosaic)
        
        # Force garbage collection
        gc.collect()
        return output_path
    except Exception as e:
        print(f"Error merging {path1} and {path2}: {str(e)}")
        raise

def batch_process_tiles(tile_paths, meta, temp_dir, batch_size=50):
    """Process tiles in small batches with intermediate file saving"""
    if len(tile_paths) <= batch_size:
        # If we have few enough tiles, process them directly
        sources = [rasterio.open(path) for path in tile_paths]
        try:
            mosaic, transform = merge(sources)
            output_path = os.path.join(temp_dir, 'final_mosaic.tif')
            
            meta.update({
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": transform
            })
            
            with rasterio.open(output_path, 'w', **meta) as dst:
                dst.write(mosaic)
            
            return output_path
        finally:
            for src in sources:
                src.close()
            gc.collect()
    
    # Process tiles in batches and create intermediate files
    intermediate_files = []
    current_batch = []
    
    print("\nProcessing initial batches...")
    with tqdm(total=len(tile_paths), dynamic_ncols=True) as pbar:
        for idx, tile_path in enumerate(tile_paths):
            current_batch.append(tile_path)
            
            if len(current_batch) == batch_size or idx == len(tile_paths) - 1:
                if current_batch:  # Only process if we have tiles
                    # Process current batch
                    sources = [rasterio.open(path) for path in current_batch]
                    try:
                        mosaic, transform = merge(sources)
                        output_path = os.path.join(temp_dir, f'batch_{len(intermediate_files)}.tif')
                        
                        meta.update({
                            "height": mosaic.shape[1],
                            "width": mosaic.shape[2],
                            "transform": transform
                        })
                        
                        with rasterio.open(output_path, 'w', **meta) as dst:
                            dst.write(mosaic)
                        
                        intermediate_files.append(output_path)
                    finally:
                        for src in sources:
                            src.close()
                
                current_batch = []
                gc.collect()
            
            pbar.update(1)
    
    # Merge intermediate files pairwise
    print("\nMerging intermediate results...")
    current_level = 0
    while len(intermediate_files) > 1:
        new_intermediates = []
        pairs_to_process = len(intermediate_files) // 2
        
        print(f"\nMerging level {current_level} - Processing {pairs_to_process} pairs...")
        with tqdm(total=pairs_to_process, dynamic_ncols=True) as pbar:
            for i in range(0, len(intermediate_files), 2):
                if i + 1 < len(intermediate_files):
                    # Create unique name for merged file
                    output_path = os.path.join(temp_dir, f'level_{current_level}_merged_{len(new_intermediates)}.tif')
                    try:
                        # Merge pair
                        merge_two_rasters(intermediate_files[i], intermediate_files[i+1], output_path, meta.copy())
                        new_intermediates.append(output_path)
                        
                        # Only remove files after successful merge
                        os.remove(intermediate_files[i])
                        os.remove(intermediate_files[i+1])
                    except Exception as e:
                        print(f"Error during merge of files {intermediate_files[i]} and {intermediate_files[i+1]}")
                        raise
                else:
                    # Odd file out, keep it for next round
                    new_intermediates.append(intermediate_files[i])
                
                pbar.update(1)
        
        intermediate_files = new_intermediates
        current_level += 1
        gc.collect()
    
    if not intermediate_files:
        raise Exception("No intermediate files remained after merging!")
        
    return intermediate_files[0]

# [Rest of the code remains the same...]

def clip_raster_with_tiles(raster_path, shapefile_path, output_path, tile_size=1024, compress=True):
    """
    Clip a raster file using a shapefile boundary by first creating tiles and keeping only
    those that intersect with the shapefile.
    """
    temp_dir = None
    try:
        # Create a temporary directory in the output directory
        output_dir = os.path.dirname(output_path)
        print("OUTPUT_PATH :: ",output_path)
        temp_dir = os.path.join(output_dir, 'temp_tiles_' + str(hash(os.path.basename(output_path))))
        print("TEMP_DIR :: ", temp_dir)
        os.makedirs(temp_dir, exist_ok=True)
        
        valid_tiles = []
        
        # Read the shapefile
        print("Reading shapefile...")
        gdf = gpd.read_file(shapefile_path)
        
        # Open the raster file
        with rasterio.open(raster_path) as src:
            # Check and reproject if needed
            if gdf.crs != src.crs:
                print(f"Reprojecting shapefile from {gdf.crs} to {src.crs}...")
                gdf = gdf.to_crs(src.crs)
            
            # Calculate the number of tiles
            n_tiles_x = int(np.ceil(src.width / tile_size))
            n_tiles_y = int(np.ceil(src.height / tile_size))
            total_tiles = n_tiles_x * n_tiles_y
            
            print(f"Creating {total_tiles} tiles ({n_tiles_x}x{n_tiles_y})...")
            
            # Prepare metadata for tiles
            meta = src.meta.copy()
            
            # Process each tile
            with tqdm(total=total_tiles, desc="Processing tiles") as pbar:
                for ty in range(n_tiles_y):
                    for tx in range(n_tiles_x):
                        # Calculate tile window
                        x_offset = tx * tile_size
                        y_offset = ty * tile_size
                        width = min(tile_size, src.width - x_offset)
                        height = min(tile_size, src.height - y_offset)
                        
                        # Create tile geometry
                        tile_bounds = rasterio.transform.xy(
                            src.transform,
                            y_offset,
                            x_offset,
                            offset='ul'
                        )
                        tile_geometry = create_tile_geometry(
                            tile_bounds[0],
                            tile_bounds[1],
                            tile_size,
                            src.transform
                        )
                        
                        # Check if tile intersects with shapefile
                        if tile_intersects_shapefile(tile_geometry, gdf):
                            # Read tile data
                            window = Window(x_offset, y_offset, width, height)
                            tile_data = src.read(window=window)
                            
                            # Update metadata for this tile
                            tile_transform = src.window_transform(window)
                            tile_meta = meta.copy()
                            tile_meta.update({
                                'height': height,
                                'width': width,
                                'transform': tile_transform,
                                'tiled': True,
                                'blockxsize': 256,
                                'blockysize': 256
                            })
                            
                            # Save tile to temporary file
                            tile_path = os.path.join(temp_dir, f'tile_{tx}_{ty}.tif')
                            with rasterio.open(tile_path, 'w', **tile_meta) as dst:
                                dst.write(tile_data)
                            valid_tiles.append(tile_path)
                        
                        pbar.update(1)
                        
                        # Force garbage collection periodically
                        if (ty * n_tiles_x + tx) % 1000 == 0:
                            gc.collect()
            
            print(f"\nFound {len(valid_tiles)} intersecting tiles")
            
            if not valid_tiles:
                raise ValueError("No tiles intersect with the shapefile!")
            
            # Merge valid tiles using batch processing
            print("Merging intersecting tiles...")
            final_mosaic_path = batch_process_tiles(valid_tiles, meta, temp_dir)
            
            # Read the final mosaic
            with rasterio.open(final_mosaic_path) as src_final:
                final_meta = src_final.meta.copy()
                if compress:
                    final_meta.update({
                        "compress": "LZW",
                        "predictor": 2
                    })
                
                # Copy the final result to the output path
                print(f"Saving final output to {output_path}...")
                shutil.copy2(final_mosaic_path, output_path)
            
            print(f"Successfully saved clipped raster to: {output_path}")
            
            # Print statistics
            print("\nClipping Statistics:")
            print(f"Input raster size: {os.path.getsize(raster_path) / (1024*1024*1024):.2f} GB")
            print(f"Output raster size: {os.path.getsize(output_path) / (1024*1024*1024):.2f} GB")
            print(f"Number of bands: {meta['count']}")
            print(f"Output dimensions: {final_meta['height']} x {final_meta['width']} pixels")
            print(f"Total tiles created: {total_tiles}")
            print(f"Intersecting tiles: {len(valid_tiles)}")
    
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        raise
    
    finally:
        # Clean up temporary directory
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                print(f"Cleaned up temporary directory: {temp_dir}")
            except Exception as e:
                print(f"Warning: Failed to clean up temporary directory {temp_dir}: {str(e)}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Clip a raster file using a shapefile boundary with tiling')
    parser.add_argument('--raster', required=True, help='Path to input raster file')
    parser.add_argument('--shapefile', required=True, help='Path to input shapefile')
    parser.add_argument('--output', required=True, help='Path for output clipped raster')
    parser.add_argument('--tile-size', type=int, default=1024, 
                        help='Size of tiles in pixels (default: 1024)')
    parser.add_argument('--no-compress', action='store_true',
                        help='Disable LZW compression for output file')
    
    args = parser.parse_args()
    
    clip_raster_with_tiles(
        args.raster,
        args.shapefile,
        args.output,
        args.tile_size,
        not args.no_compress
    )

