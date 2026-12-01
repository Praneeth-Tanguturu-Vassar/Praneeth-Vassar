import rasterio
from rasterio.mask import mask
import geopandas as gpd
from shapely.geometry import mapping
import os
from tqdm import tqdm
import numpy as np
from rasterio.warp import calculate_default_transform, reproject
from rasterio.windows import Window
from rasterio.features import geometry_mask
import warnings
warnings.filterwarnings('ignore')

def clip_raster_with_shapefile(raster_path, shapefile_path, output_path, chunk_size=4096, compress=True):
    """
    Clip a large raster file using a shapefile boundary with memory-efficient processing.
    
    Parameters:
    -----------
    raster_path : str
        Path to the input raster file
    shapefile_path : str
        Path to the input shapefile
    output_path : str
        Path where the clipped raster will be saved
    chunk_size : int
        Size of chunks to process at a time (default: 4096)
    """
    try:
        # Read the shapefile
        print("Reading shapefile...")
        gdf = gpd.read_file(shapefile_path)
        
        # Open the raster file
        with rasterio.open(raster_path) as src:
            # Check and reproject if needed
            if gdf.crs != src.crs:
                print(f"Reprojecting shapefile from {gdf.crs} to {src.crs}...")
                gdf = gdf.to_crs(src.crs)
            
            # Get the geometries in the correct format
            geometries = [mapping(geom) for geom in gdf.geometry]
            
            # Create mask for the entire raster extent
            print("Creating mask from geometries...")
            mask_array = geometry_mask(
                geometries,
                out_shape=(src.height, src.width),
                transform=src.transform,
                invert=True,
            )
            
            # Get bounds of masked area
            print("Calculating bounds of the masked area...")
            mask_indices = np.where(mask_array)
            if len(mask_indices[0]) == 0:
                raise ValueError("No overlap between shapefile and raster!")
                
            min_row, max_row = np.min(mask_indices[0]), np.max(mask_indices[0])
            min_col, max_col = np.min(mask_indices[1]), np.max(mask_indices[1])
            
            # Get the nodata value, ensuring it's a valid numeric type
            nodata = src.nodata if src.nodata is not None else 0
            
            # Prepare output metadata
            out_meta = src.meta.copy()
            out_transform = src.transform * src.transform.translation(
                min_col, min_row
            )
            
            # Prepare metadata update
            metadata_update = {
                "driver": "GTiff",
                "height": max_row - min_row + 1,
                "width": max_col - min_col + 1,
                "transform": out_transform,
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
                "nodata": nodata  # Use the validated nodata value
            }
            
            # Add compression if enabled
            if compress:
                metadata_update.update({
                    "compress": "LZW",
                    "predictor": 2  # Added for better compression
                })
                
            out_meta.update(metadata_update)
            
            # Calculate total number of chunks
            total_chunks = ((max_row - min_row + chunk_size) // chunk_size) * \
                         ((max_col - min_col + chunk_size) // chunk_size)
            print(f"Total chunks to process: {total_chunks}")
            
            # Process the raster in chunks with progress bar
            print("Processing raster in chunks...")
            with rasterio.open(output_path, "w", **out_meta) as dest:
                with tqdm(total=total_chunks, dynamic_ncols=True, desc="Chunks processed") as pbar:
                    for y in range(min_row, max_row + 1, chunk_size):
                        for x in range(min_col, max_col + 1, chunk_size):
                            # Calculate current chunk size
                            width = min(chunk_size, max_col - x + 1)
                            height = min(chunk_size, max_row - y + 1)
                            
                            # Read chunk
                            window = Window(x, y, width, height)
                            data = src.read(window=window)
                            
                            # Apply mask to chunk
                            chunk_mask = mask_array[y:y+height, x:x+width]
                            data = np.where(chunk_mask, data, nodata)
                            
                            # Ensure data is in the correct format
                            if data.dtype != out_meta['dtype']:
                                data = data.astype(out_meta['dtype'])
                            
                            # Write chunk
                            dest_window = Window(
                                x - min_col, 
                                y - min_row,
                                width,
                                height
                            )
                            dest.write(data, window=dest_window)
                            
                            pbar.update(1)
            
            print(f"Successfully saved clipped raster to: {output_path}")
            
            # Print statistics
            print("\nClipping Statistics:")
            print(f"Input raster size: {os.path.getsize(raster_path) / (1024*1024*1024):.2f} GB")
            print(f"Output raster size: {os.path.getsize(output_path) / (1024*1024*1024):.2f} GB")
            print(f"Number of bands: {src.count}")
            print(f"Output dimensions: {out_meta['height']} x {out_meta['width']} pixels")
            print(f"Processed area: {(max_row-min_row+1)*(max_col-min_col+1)} pixels")
            
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        raise

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Clip a large raster file using a shapefile boundary')
    parser.add_argument('--raster', required=True, help='Path to input raster file')
    parser.add_argument('--shapefile', required=True, help='Path to input shapefile')
    parser.add_argument('--output', required=True, help='Path for output clipped raster')
    parser.add_argument('--chunk-size', type=int, default=4096, 
                        help='Chunk size for processing (default: 4096)')
    parser.add_argument('--no-compress', action='store_true',
                        help='Disable LZW compression for output file')
    
    args = parser.parse_args()
    
    clip_raster_with_shapefile(
        args.raster,
        args.shapefile,
        args.output,
        args.chunk_size,
        not args.no_compress
    )

