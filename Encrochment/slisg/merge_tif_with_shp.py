import rasterio
from rasterio.features import rasterize
import geopandas as gpd
import numpy as np

def merge_with_shapefile(tif_path, shapefile_path, output_path):
    """
    Merge a classification TIF file (with values 0,1,2) with a polygon shapefile.
    The polygons will be rasterized and assigned value 3 in the output.
    
    Parameters:
    tif_path (str): Path to the classification TIF file
    shapefile_path (str): Path to the polygon shapefile
    output_path (str): Path for the output merged TIF file
    """
    # Read the TIF file
    with rasterio.open(tif_path) as src:
        tif_data = src.read(1)  # Read the first band
        profile = src.profile.copy()  # Copy the metadata for output
        transform = src.transform
        
        # Read the shapefile
        gdf = gpd.read_file(shapefile_path)
        
        # Reproject shapefile to match the TIF's CRS if needed
        if gdf.crs != src.crs:
            gdf = gdf.to_crs(src.crs)
        
        # Rasterize the polygons
        shapes = [(geometry, 1) for geometry in gdf.geometry]
        rasterized = rasterize(
            shapes,
            out_shape=tif_data.shape,
            transform=transform,
            fill=0,
            dtype=np.uint8
        )
        
        # Create the merged data
        merged_data = tif_data.copy()
        
        # Where rasterized polygons exist (value 1), set value to 3
        merged_data[rasterized == 1] = 3
        
        # Update the metadata for the output file
        profile.update(
            dtype=rasterio.uint8,  # Ensure output type can handle values 0-3
            count=1,
            nodata=None
        )
        
        # Write the merged result
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(merged_data, 1)
            # Update class metadata
            dst.update_tags(
                CLASS_VALUES="0,1,2,3",
                CLASS_NAMES="Background,Building,Vegetation,ShapefileArea"
            )
    
    return output_path

