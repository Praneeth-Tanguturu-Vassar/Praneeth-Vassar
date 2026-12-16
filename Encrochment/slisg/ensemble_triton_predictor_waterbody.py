import sys
from pathlib import Path
import os
from skimage import io
from osgeo import gdal
from scipy import ndimage
#import tensorflow as tf
import rasterio
import numpy as np
from tqdm import tqdm
#from model import create_unet_model
import yaml
import tritonclient.http as triton_client
from skimage import exposure


class EnsemblePredictor:
    """Predictor class for ensemble prediction with multiple semantic segmentation models"""
    
    def __init__(self, config_path='config/config.yaml', class_priority=None):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.tile_size = 256
        self.overlap = 32
        self.channels = self.config['data']['channels']
        self.models = {}
        self.thresholds = {}
        
        # Class mapping
        self.CLASS_BACKGROUND = 0
        self.CLASS_BUILDING = 1
        self.CLASS_VEGETATION = 2
        self.CLASS_WATER = 3
        
        # Define class priority (highest to lowest), used only as a TIE-BREAK
        # when two models fire on the same pixel with near-equal confidence
        # (see resolve_conflicts). NOTE: Water is placed above Vegetation here
        # on purpose. Open water tends to have very low spectral variance,
        # which historically caused the vegetation model to fire spurious
        # low-to-moderate confidence over water (see normalize_tile /
        # preprocess_tile_for_vegetation_5ch fixes below for the root cause).
        # Preferring Water over Vegetation in ties prevents those false
        # vegetation-in-water patches without needing a hard override.
        self.class_priority = class_priority if class_priority is not None else [
            self.CLASS_BUILDING,
            self.CLASS_WATER,
            self.CLASS_VEGETATION
        ]
        self.max_batch_size = 16
        try:
            self.client = triton_client.InferenceServerClient(url="localhost:8000", network_timeout=300.0)
        except Exception as e:
            print(f'Unable to Connect to Triton {e}')
        self.input_name = "input_1"
        self.output_name = "conv2d_41" 
        
        # Validate class priority
        valid_classes = {self.CLASS_BUILDING, self.CLASS_VEGETATION , self.CLASS_WATER}
        if not set(self.class_priority) == valid_classes:
            raise ValueError("Class priority must contain exactly the classes: Building(1), Vegetation(2), and Water(3)")
    
    def load_models(self, model_paths):
        """
        Load multiple models with their respective thresholds
        
        Args:
            model_paths: dict with keys as model names and values as tuples of (model_path, threshold)
            e.g., {
                'building': ('path/to/building_model.h5', 0.444),
                'vegetation': ('path/to/vegetation_model.h5', 0.5),
                'water': ('path/to/water_model.h5', 0.6)
            }
        """
        for name, (model_name, threshold, input_name, output_name) in model_paths.items():
            # print(f"Loading {name} model from {model_path}...")
            # model = create_unet_model(self.config)
            # model.load_weights(model_path)
            self.thresholds[name] = threshold
            self.models[name] = {
                'model_name': model_name,
                'input_name': input_name,
                'output_name': output_name
            }

    def minMax(self, band):
        band = np.float32(band)       
        band = (band - band.min()) / (band.max() - band.min())  
        return band
    
    def change_projection(self, inputfile, referencefile):
        print("Changing Projection...\n")
        file = inputfile
        outfile = inputfile
        ds = gdal.Open(file)
        # band = ds.GetRasterBand(1)
        arr = ds.ReadAsArray()
        # print(arr.shape)
        if len(arr.shape) == 3:
            num = arr.shape[0]
            ds_ref = gdal.Open(referencefile)
            geotrans = ds_ref.GetGeoTransform()
            proj = ds_ref.GetProjection()
            driver = gdal.GetDriverByName("GTiff")
            outdata = driver.Create(outfile, arr.shape[2], arr.shape[1], arr.shape[0], gdal.GDT_Float32)
            outdata.SetGeoTransform(geotrans)  ##sets same geotransform as input
            outdata.SetProjection(proj)  ##sets same projection as input
            # outdata.GetRasterBand(1).WriteArray(arr)
            for i in range(1, int(num) + 1):
                # print(arr.shape)
                outdata.GetRasterBand(i).WriteArray(arr[i - 1, :, :])
                outdata.GetRasterBand(i).SetNoDataValue(10000)
            # outdata.GetRasterBand(1).SetNoDataValue(10000)##if you want these values transparent
            outdata.FlushCache()  ##saves to disk!!
            outdata = None
            band = None
            ds = None
        elif len(arr.shape) == 2:
            [cols, rows] = arr.shape
            ds_ref = gdal.Open(referencefile)
            geotrans = ds_ref.GetGeoTransform()
            proj = ds_ref.GetProjection()
            driver = gdal.GetDriverByName("GTiff")
            outdata = driver.Create(outfile, rows, cols, 1, gdal.GDT_Float32)
            outdata.SetGeoTransform(geotrans)  ##sets same geotransform as input
            outdata.SetProjection(proj)  ##sets same projection as input
            outdata.GetRasterBand(1).WriteArray(arr)
            outdata.GetRasterBand(1).SetNoDataValue(10000)  ##if you want these values transparent
            outdata.FlushCache()  ##saves to disk!!
            outdata = None
            band = None
            ds = None


    def add_sobel_filter(self, image):
        try:
            img = io.imread(image)
            img2 = gdal.Open(image)
            arr = img2.ReadAsArray()

            dra_img = []
            for band in range(img.shape[2] - 1):
                arr1 = img[:, :, 2 - band]
                arr2 = arr1.copy()
                arr2[arr2 > 0] = 1
                thr1 = round(np.percentile(arr1[arr1 > 0], 2.5))
                thr2 = round(np.percentile(arr1[arr1 > 0], 99))
                arr1[arr1 < thr1] = thr1
                arr1[arr1 > thr2] = thr2
                arr1 = (arr1 - thr1) / (thr2 - thr1)
                arr1 = arr1 * 255.
                arr1 = np.uint8(arr1)
                arr1[arr1 == 0] = 1.
                arr2 = np.uint8(arr2)
                arr1 = arr1 * arr2
                dra_img.append(arr1)
            dra_img = np.array(dra_img)
            dra_img = np.rollaxis(dra_img, 0, 3)
            dra_img = np.uint8(dra_img)
            b1 = dra_img[:, :, 0]
            b2 = dra_img[:, :, 1]
            b3 = dra_img[:, :, 2]
            b1 = self.minMax(b1)
            b2 = self.minMax(b2)
            b3 = self.minMax(b3)

            grey1 = (b1 + b2 + b3) / 3

            grey2 = grey1.copy()
            grey2[grey2 > 0] = 1
            grey = grey1.copy()
            grey = grey[grey != 0]
            thr1 = grey.mean() - 2 * grey.std()
            thr2 = grey.mean() + 2 * grey.std()
            grey1[grey1 < thr1] = thr1
            grey1[grey1 > thr2] = thr2
            grey1 = (grey1 - thr1) / (thr2 - thr1)
            sobelx = ndimage.sobel(grey1, 0)
            sobely = ndimage.sobel(grey1, 1)
            sobel = np.hypot(sobelx, sobely)
            sobelMinStd = (sobel - sobel.min()) / (sobel.std())
            sobelMinStd = sobelMinStd * grey2
            sobelMinStd = np.reshape(sobelMinStd, (b1.shape[0], b1.shape[1], 1))
            base_name = os.path.splitext(os.path.basename(image))[0]
            output_dir = os.path.dirname(image)
            rgb_sobel_path = os.path.join(output_dir, f"{base_name}_rgb_sobel.tif")
            b1 = np.reshape(b1, (b1.shape[0], b1.shape[1], 1))
            b2 = np.reshape(b2, (b1.shape[0], b1.shape[1], 1))
            b3 = np.reshape(b3, (b1.shape[0], b1.shape[1], 1))
            img = np.concatenate((b1, b2, b3), axis=-1)
            rgbsobelMinStd = np.concatenate((img, sobelMinStd), axis=-1)
            self.change_projection(rgb_sobel_path, image)
            io.imsave(rgb_sobel_path, rgbsobelMinStd)
            return rgb_sobel_path
        except Exception as e:
            print(f"Error in add_sobel_filter: {str(e)}")
            import traceback
            traceback.print_exc()
            return image


    def preprocess_sobel_image_old(self, image):
        # Normalize each channel using percentile-based normalization
        processed = np.zeros_like(image, dtype=np.float32)
        for j in range(self.channels):
            channel = image[:, :, j]
            min_val = np.percentile(channel, 2)
            max_val = np.percentile(channel, 98)
            processed[:, :, j] = np.clip((channel - min_val) / (max_val - min_val), 0, 1)
        return processed

    def normalize_channel_veg(self, channel):
        """
        Advanced channel normalization with adaptive histogram equalization.
        
        Args:
            channel (numpy.ndarray): Input channel to normalize
        
        Returns:
            numpy.ndarray: Normalized and enhanced channel
        """
        try:
            from skimage import exposure
            
            # Convert to float32
            channel = channel.astype(np.float32)
            
            # Skip if channel is all zeros
            if np.all(channel == 0):
                return channel
            
            # Remove extreme outliers while preserving the overall distribution
            try:
                # Use percentiles to determine min and max
                min_val = np.percentile(channel[channel > 0], 1)
                max_val = np.percentile(channel[channel > 0], 99)
            except Exception:
                # Fallback to min and max if percentiles fail
                min_val = np.min(channel)
                max_val = np.max(channel)
            
            # Clip to remove extreme values
            channel = np.clip(channel, min_val, max_val)
            
            # Normalize to [0, 1] range
            channel = (channel - min_val) / (max_val - min_val)
            
            # Apply Adaptive Histogram Equalization (CLAHE)
            # This enhances local contrast and helps in feature visibility
            channel = exposure.equalize_adapthist(channel)
            
            # Additional clipping to ensure values are strictly between 0 and 1
            channel = np.clip(channel, 0, 1)
            
            return channel
            
        except ImportError:
            print("scikit-image not available. Falling back to basic normalization.")
            # Fallback normalization if scikit-image is not installed
            if np.all(channel == 0):
                return channel
            
            # Normalize to [0, 1] range
            channel = channel.astype(np.float32)
            channel = (channel - np.min(channel)) / (np.max(channel) - np.min(channel))
            return channel
        
        except Exception as e:
            print(f"Normalization error: {str(e)}")
            return np.zeros_like(channel)


    def preprocess_sobel_image(self, image):
        # Create an empty array with the same shape as the input image
        processed = np.zeros_like(image, dtype=np.float32)
        
        # Process each channel individually
        for j in range(self.channels):
            # Extract the channel
            channel = image[:, :, j]
            
            # Apply the normalize_channel_veg function
            processed[:, :, j] = self.normalize_channel_veg(channel)
        
        return processed

    def preprocess_rgb_image_old(self, img):
        img = img.astype(np.float32) / 255.0
        return img

    def preprocess_rgb_image(self, img):
        """Preprocess input image"""
        img = img.astype(np.float32)
        for i in range(img.shape[-1]):
            band = img[:, :, i]
            band = (band - np.min(band)) / (np.max(band) - np.min(band))
            img[:, :, i] = exposure.equalize_adapthist(band)
        return img


    # ------------------------------------------------------------------
    # NEW: scene-level (global) normalization statistics.
    #
    # Root-cause fix: apply_sobel_to_tile_waterbody() and
    # preprocess_tile_for_vegetation_5ch() used to call np.min()/np.max()
    # on EACH 256x256 tile independently. Over open water, the real
    # dynamic range within a single tile is tiny (a few DN of sensor
    # noise), so stretching that to fill [0, 1] amplifies noise into
    # what looks like real spectral variation -- which is enough to push
    # NDVI (and the vegetation model's confidence) past its threshold on
    # pixels that are just water. Computing min/max ONCE over the whole
    # (valid-data) image and reusing it for every tile keeps a water
    # pixel's normalized value consistent no matter which tile it lands
    # in, which removes that spurious signal at the source.
    # ------------------------------------------------------------------
    def compute_global_stats(self, image, valid_mask, lower_pct=1, upper_pct=99):
        """
        Compute per-channel global min/max (percentile-based, robust to
        outliers) using only valid (non-NoData) pixels of the full scene.

        Args:
            image: (H, W, C) array of the full input image.
            valid_mask: (H, W) boolean array, True where pixel is valid data.
            lower_pct/upper_pct: percentile clip to avoid a few hot/dead
                pixels blowing out the whole scene's normalization range.

        Returns:
            dict with 'min' and 'max' arrays of length C.
        """
        n_channels = image.shape[-1]
        stats = {
            'min': np.zeros(n_channels, dtype=np.float32),
            'max': np.ones(n_channels, dtype=np.float32)
        }
        for c in range(n_channels):
            channel_valid = image[:, :, c][valid_mask]
            if channel_valid.size == 0:
                # No valid pixels at all for this channel — fall back to
                # a no-op range so downstream code doesn't divide by zero.
                stats['min'][c] = 0.0
                stats['max'][c] = 1.0
                continue

            min_val = float(np.percentile(channel_valid, lower_pct))
            max_val = float(np.percentile(channel_valid, upper_pct))

            if max_val - min_val < 1e-7:
                # Percentile clipping collapsed the range (e.g. a very
                # uniform channel) — fall back to true min/max.
                min_val = float(channel_valid.min())
                max_val = float(channel_valid.max())
                if max_val - min_val < 1e-7:
                    max_val = min_val + 1.0

            stats['min'][c] = min_val
            stats['max'][c] = max_val

        print(f"[GlobalStats] min={stats['min']}, max={stats['max']}")
        return stats


    def apply_sobel_to_tile_waterbody(self, tile, global_stats=None):
        if tile.shape[2] != 4:
            raise ValueError("Input tile must have 4 channels (RGB + NIR).")
        
        tile = tile.astype(np.float32)
        
        # STEP 1: Compute Sobel from RGB EXACTLY as training
        image_rgb = tile[:, :, :3]
        grayscale = np.dot(image_rgb, [0.299, 0.587, 0.114])
        
        sobel_x = ndimage.sobel(grayscale, axis=0)
        sobel_y = ndimage.sobel(grayscale, axis=1)
        sobel = np.hypot(sobel_x, sobel_y)
        
        # Normalize EXACTLY as training: mean + 3*std clipping
        mean = np.mean(sobel)
        std = np.std(sobel)
        upper_limit = mean + 3 * std
        sobel = np.clip(sobel, 0, upper_limit)
        sobel_norm = (sobel - 0) / max(upper_limit, 1e-7)
        sobel_norm = np.expand_dims(sobel_norm, axis=-1)
        
        # STEP 2: Concatenate to 5 channels: RGB + NIR + Sobel
        tile_5ch = np.concatenate([tile, sobel_norm], axis=-1)
        
        # STEP 3: Normalize all 5 channels.
        # CHANGED: channels 0-3 (RGB + NIR) now use scene-level global
        # min/max (when provided) instead of per-tile min/max, so a
        # near-uniform water tile no longer gets its noise stretched
        # into a false signal. The Sobel channel (index 4) is a
        # per-tile derived feature with no scene-level equivalent, so
        # it still uses its own tile min/max as before.
        normalized_tile = np.zeros_like(tile_5ch, dtype=np.float32)
        for c in range(5):
            channel = tile_5ch[:, :, c]
            if global_stats is not None and c < 4:
                min_val = global_stats['min'][c]
                max_val = global_stats['max'][c]
            else:
                min_val = np.min(channel)
                max_val = np.max(channel)

            if max_val - min_val > 1e-7:
                # Clip because global min/max (from percentiles) may not
                # bound every tile's local extremes.
                normalized_tile[:, :, c] = np.clip(
                    (channel - min_val) / (max_val - min_val), 0, 1
                )
            else:
                normalized_tile[:, :, c] = 0.0
        
        return normalized_tile
    

    def compute_ndvi(self, red, nir):
        epsilon = 1e-7
        denominator = nir + red + epsilon
        
        # Calculate NDVI
        ndvi = (nir - red) / denominator
        
        # Clip to valid range [-1, 1]
        ndvi = np.clip(ndvi, -1, 1)
        
        # Normalize to [0, 1] for consistency with other channels
        # Map [-1, 1] → [0, 1]
        ndvi_normalized = (ndvi + 1) / 2.0
        
        return ndvi_normalized
    
    def preprocess_tile_for_vegetation_5ch(self, tile, global_stats=None):
        tile_4ch = tile.astype(np.float32)

        # CHANGED: use scene-level global min/max (when provided) instead
        # of per-tile min/max — see compute_global_stats() docstring for
        # why this matters over open water. NDVI is computed from these
        # normalized Red/NIR values, so noisy per-tile normalization was
        # the direct cause of spurious "vegetation" confidence over water.
        normalized_tile = np.zeros((tile.shape[0], tile.shape[1], 4), dtype=np.float32)
        for c in range(4):
            channel = tile_4ch[:, :, c]
            if global_stats is not None:
                min_val = global_stats['min'][c]
                max_val = global_stats['max'][c]
            else:
                min_val = np.min(channel)
                max_val = np.max(channel)

            if max_val - min_val > 1e-7:  # Same epsilon as training
                normalized_tile[:, :, c] = np.clip(
                    (channel - min_val) / (max_val - min_val), 0, 1
                )
            else:
                normalized_tile[:, :, c] = 0.0
        
        # Extract normalized Red and NIR
        red = normalized_tile[:, :, 0]   # Red is band 0
        nir = normalized_tile[:, :, 3]   # NIR is band 3
        
        # Compute NDVI (EXACTLY as training)
        ndvi = self.compute_ndvi(red, nir)
        ndvi = np.expand_dims(ndvi, axis=-1)  # Shape: (H, W, 1)
        
        # Stack all 5 channels: RGB + NIR + NDVI
        tile_5ch = np.concatenate([normalized_tile, ndvi], axis=-1)
        
        return tile_5ch



    def filter_tiles(self, tiles):
        """
        Remove tiles that cause normalization errors (where min==max in percentiles)
        Returns filtered list of tiles and their positions
        """
        good_tiles = []
        good_positions = []
        
        for tile, position in tiles:
            try:
                has_valid_data = True
                
                # Check each channel for normalization issues
                for channel in range(tile.shape[-1]):
                    channel_data = tile[:, :, channel]
                    min_val = np.percentile(channel_data, 2)
                    max_val = np.percentile(channel_data, 98)
                    
                    if min_val >= max_val or np.isnan(min_val) or np.isnan(max_val):
                        has_valid_data = False
                        print(f"Removing problematic tile at position {position}")
                        break
                
                if has_valid_data:
                    if (tile.shape[0] != self.tile_size or tile.shape[1] != self.tile_size):
                        print(f"Removing tile with incorrect shape: {tile.shape}")
                        continue
                        
                    good_tiles.append(tile)
                    good_positions.append(position)
                    
            except Exception as e:
                print(f"Error processing tile at position {position}: {str(e)}")
                continue
                
        print(f"Removed {len(tiles) - len(good_tiles)} problematic tiles")
        print(f"Remaining tiles: {len(good_tiles)}")
        
        return good_tiles, good_positions

    def create_tiles_new(self, image):
        """Create tiles from image with overlap and filter problematic ones"""
        h, w, c = image.shape
        tiles = []
        positions = []
        
        stride = self.tile_size - self.overlap
        n_h = int(np.ceil((h - self.overlap) / stride))
        n_w = int(np.ceil((w - self.overlap) / stride))
        
        pad_h = stride * n_h + self.overlap - h
        pad_w = stride * n_w + self.overlap - w
        
        if pad_h > 0 or pad_w > 0:
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        
        # Create tiles and positions
        tile_position_pairs = []
        for i in range(n_h):
            for j in range(n_w):
                h_start = i * stride
                w_start = j * stride
                h_end = h_start + self.tile_size
                w_end = w_start + self.tile_size
                
                tile = image[h_start:h_end, w_start:w_end, :]
                position = (h_start, h_end, w_start, w_end)
                tile_position_pairs.append((tile, position))
        
        # Filter problematic tiles
        filtered_tiles, filtered_positions = self.filter_tiles(tile_position_pairs)
        
        return np.array(filtered_tiles), filtered_positions, (h, w), (n_h, n_w)


    def create_tiles(self, image):
        """Create tiles from image with overlap"""
        h, w, c = image.shape
        tiles = []
        positions = []
        
        stride = self.tile_size - self.overlap
        n_h = int(np.ceil((h - self.overlap) / stride))
        n_w = int(np.ceil((w - self.overlap) / stride))
        
        pad_h = stride * n_h + self.overlap - h
        pad_w = stride * n_w + self.overlap - w
        
        if pad_h > 0 or pad_w > 0:
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        
        for i in range(n_h):
            for j in range(n_w):
                h_start = i * stride
                w_start = j * stride
                h_end = h_start + self.tile_size
                w_end = w_start + self.tile_size
                
                tile = image[h_start:h_end, w_start:w_end, :]
                tiles.append(tile)
                positions.append((h_start, h_end, w_start, w_end))
        
        return np.array(tiles), positions, (h, w), (n_h, n_w)

    def apply_augmentation(self, tile):
        """Apply test-time augmentation to a tile including transpose operations"""
        augmented_tiles = []

        # Original tile
        augmented_tiles.append(tile)  # 0: original

        # Flips
        augmented_tiles.append(np.fliplr(tile))  # 1: horizontal flip
        augmented_tiles.append(np.flipud(tile))  # 2: vertical flip

        # Rotations
        augmented_tiles.append(np.rot90(tile, k=1))  # 3: 90 degrees
        augmented_tiles.append(np.rot90(tile, k=2))  # 4: 180 degrees
        augmented_tiles.append(np.rot90(tile, k=3))  # 5: 270 degrees

        # Transposes
        augmented_tiles.append(np.transpose(tile, (1, 0, 2)))  # 6: basic transpose
        augmented_tiles.append(np.transpose(np.rot90(tile, k=1), (1, 0, 2)))  # 7: transpose + 90
        augmented_tiles.append(np.transpose(np.rot90(tile, k=2), (1, 0, 2)))  # 8: transpose + 180
        augmented_tiles.append(np.transpose(np.rot90(tile, k=3), (1, 0, 2)))  # 9: transpose + 270

        return np.array(augmented_tiles)

    def merge_augmented_predictions(self, predictions):
        """Merge predictions from augmented tiles including transposed versions"""
        # Reverse the augmentations
        pred_original = predictions[0]
        pred_fliplr = np.fliplr(predictions[1])
        pred_flipud = np.flipud(predictions[2])
        pred_rot90_1 = np.rot90(predictions[3], k=-1)
        pred_rot90_2 = np.rot90(predictions[4], k=-2)
        pred_rot90_3 = np.rot90(predictions[5], k=-3)

        # Reverse transpose operations
        pred_transpose = np.transpose(predictions[6], (1, 0, 2))
        pred_transpose_rot90_1 = np.rot90(np.transpose(predictions[7], (1, 0, 2)), k=-1)
        pred_transpose_rot90_2 = np.rot90(np.transpose(predictions[8], (1, 0, 2)), k=-2)
        pred_transpose_rot90_3 = np.rot90(np.transpose(predictions[9], (1, 0, 2)), k=-3)

        # Average all predictions
        merged = np.mean([
            pred_original,
            pred_fliplr,
            pred_flipud,
            pred_rot90_1,
            pred_rot90_2,
            pred_rot90_3,
            pred_transpose,
            pred_transpose_rot90_1,
            pred_transpose_rot90_2,
            pred_transpose_rot90_3
        ], axis=0)

        return merged

    def merge_predictions(self, predictions, positions, original_shape):
        """Merge predictions back into a single image"""
        h, w = original_shape
        merged = np.zeros((h, w, 1))
        counts = np.zeros((h, w, 1))
        
        weight = np.ones((self.tile_size, self.tile_size, 1))
        if self.overlap > 0:
            for i in range(self.overlap):
                weight[i, :, :] *= (i / self.overlap)
                weight[-(i+1), :, :] *= (i / self.overlap)
                weight[:, i, :] *= (i / self.overlap)
                weight[:, -(i+1), :] *= (i / self.overlap)
        
        for pred, (h_start, h_end, w_start, w_end) in zip(predictions, positions):
            h_end = min(h_end, h)
            w_end = min(w_end, w)
            h_size = h_end - h_start
            w_size = w_end - w_start
            
            merged[h_start:h_end, w_start:w_end, :] += (
                pred[:h_size, :w_size, :] * weight[:h_size, :w_size, :]
            )
            counts[h_start:h_end, w_start:w_end, :] += weight[:h_size, :w_size, :]
        
        merged = np.divide(merged, counts, where=counts > 0)
        return merged

    def resolve_conflicts(self, predictions, confidence_threshold=0.5):
        building_conf   = predictions['building']
        vegetation_conf = predictions['vegetation']
        water_conf      = predictions['water']
    
        building_mask   = building_conf   > self.thresholds['building']
        vegetation_mask = vegetation_conf > self.thresholds['vegetation']
        water_mask      = water_conf      > self.thresholds['water']
    
        # Start with background everywhere
        final_mask = np.zeros_like(building_conf, dtype=np.uint8)
    
        # Count how many models fire per pixel
        prediction_count = (
            building_mask.astype(np.uint8) +
            vegetation_mask.astype(np.uint8) +
            water_mask.astype(np.uint8)
        )
    
        # -------------------------------------------------------
        # Case 1: Only one model fires → assign directly
        # -------------------------------------------------------
        only_building   = building_mask   & ~vegetation_mask & ~water_mask
        only_vegetation = vegetation_mask & ~building_mask   & ~water_mask
        only_water      = water_mask      & ~building_mask   & ~vegetation_mask
    
        final_mask[only_building]   = self.CLASS_BUILDING
        final_mask[only_vegetation] = self.CLASS_VEGETATION
        final_mask[only_water]      = self.CLASS_WATER
    
        # -------------------------------------------------------
        # Case 2: Multiple models fire → resolve by confidence
        # -------------------------------------------------------
        conflict_mask = prediction_count > 1
    
        if np.any(conflict_mask):
            # Stack confidences: shape (3, H, W)
            conf_stack = np.stack([
                np.where(building_mask,   building_conf,   0.0),
                np.where(vegetation_mask, vegetation_conf, 0.0),
                np.where(water_mask,      water_conf,      0.0)
            ], axis=0)
    
            # Class labels matching the stack order
            class_labels = np.array([
                self.CLASS_BUILDING,
                self.CLASS_VEGETATION,
                self.CLASS_WATER
            ])
    
            # Get top two confidences to check the 0.1 gap rule
            sorted_conf = np.sort(conf_stack, axis=0)[::-1]  # descending
            top1_conf   = sorted_conf[0]
            top2_conf   = sorted_conf[1]
            gap         = top1_conf - top2_conf
    
            # Where gap > 0.1 → take highest confidence class
            clear_winner = conflict_mask & (gap > 0.1)
            best_idx     = np.argmax(conf_stack, axis=0)
            final_mask[clear_winner] = class_labels[best_idx[clear_winner]]
    
            # Where gap <= 0.1 → use class priority.
            # CHANGED: self.class_priority now defaults to
            # [BUILDING, WATER, VEGETATION] (see __init__ comment), so
            # for tied Water/Vegetation pixels Water now wins instead of
            # Vegetation. This directly fixes the "vegetation islands in
            # open water" artifact — that pattern was previously the
            # designed behavior (Vegetation outranked Water in ties),
            # not a code bug, so this line is the actual behavioral fix.
            tied = conflict_mask & (gap <= 0.1)
            if np.any(tied):
                # Apply in reverse priority order so highest priority wins last
                for priority_class in reversed(self.class_priority):
                    if priority_class == self.CLASS_BUILDING:
                        mask_for_class = building_mask
                    elif priority_class == self.CLASS_VEGETATION:
                        mask_for_class = vegetation_mask
                    elif priority_class == self.CLASS_WATER:
                        mask_for_class = water_mask
                    else:
                        continue
                    final_mask[tied & mask_for_class] = priority_class
    
        return final_mask

    def apply_sobel_to_tile(self, tile):
            try:
                img = tile.astype(np.float32)
                dra_img = []
                for band in range(img.shape[2] - 1):
                    arr1 = img[:, :, 2 - band]
                    arr2 = arr1.copy()
                    arr2[arr2 > 0] = 1
                    thr1 = round(np.percentile(arr1[arr1 > 0], 2.5))
                    thr2 = round(np.percentile(arr1[arr1 > 0], 99))
                    arr1[arr1 < thr1] = thr1
                    arr1[arr1 > thr2] = thr2
                    arr1 = (arr1 - thr1) / (thr2 - thr1)
                    arr1 = arr1 * 255.
                    arr1 = np.uint8(arr1)
                    arr1[arr1 == 0] = 1.
                    arr2 = np.uint8(arr2)
                    arr1 = arr1 * arr2
                    dra_img.append(arr1)
                dra_img = np.array(dra_img)
                dra_img = np.rollaxis(dra_img, 0, 3)
                dra_img = np.uint8(dra_img)
                b1 = dra_img[:, :, 0]
                b2 = dra_img[:, :, 1]
                b3 = dra_img[:, :, 2]
                b1 = self.minMax(b1)
                b2 = self.minMax(b2)
                b3 = self.minMax(b3)

                grey1 = (b1 + b2 + b3) / 3
                grey2 = grey1.copy()
                grey2[grey2 > 0] = 1
                grey = grey1.copy()
                grey = grey[grey != 0]
                thr1 = grey.mean() - 2 * grey.std()
                thr2 = grey.mean() + 2 * grey.std()
                grey1[grey1 < thr1] = thr1
                grey1[grey1 > thr2] = thr2
                grey1 = (grey1 - thr1) / (thr2 - thr1)
                sobelx = ndimage.sobel(grey1, 0)
                sobely = ndimage.sobel(grey1, 1)
                sobel = np.hypot(sobelx, sobely)

                # Add check for division by zero
                std = sobel.std()
                if std == 0:
                    sobelMinStd = np.zeros_like(sobel)
                else:
                    sobelMinStd = (sobel - sobel.min()) / std

                sobelMinStd = sobelMinStd * grey2
                sobelMinStd = np.reshape(sobelMinStd, (b1.shape[0], b1.shape[1], 1))

                b1 = np.reshape(b1, (b1.shape[0], b1.shape[1], 1))
                b2 = np.reshape(b2, (b1.shape[0], b1.shape[1], 1))
                b3 = np.reshape(b3, (b1.shape[0], b1.shape[1], 1))
                img = np.concatenate((b1, b2, b3), axis=-1)
                rgbsobelMinStd = np.concatenate((img, sobelMinStd), axis=-1)
                return rgbsobelMinStd
            except Exception as e:
                print(f"Error in add_sobel_filter: {str(e)}")
                import traceback
                traceback.print_exc()
                return tile  # Return original tile instead of undefined 'image'
                
    def preprocess_tile_for_ann(self, tile, window_size=3):
        """Flattens a 256x256x4 tile into a (65536, 36) array for the ANN."""
        # 1. Normalize identical to ANN training
        t_data = tile.astype(np.float32).copy()
        t_data[:, :, 0] /= 2047.0
        t_data[:, :, 1] /= 2047.0
        t_data[:, :, 2] /= 2047.0
        t_data[:, :, 3] /= 2585.0
        
        # 2. Extract 36 features per pixel using edge padding
        pad = window_size // 2
        padded = np.pad(t_data, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')
        
        features = []
        for dy in range(window_size):
            for dx in range(window_size):
                view = padded[dy:dy+t_data.shape[0], dx:dx+t_data.shape[1], :]
                features.append(view)
                
        # Stack into (256, 256, 36) and flatten to (65536, 36)
        stacked = np.concatenate(features, axis=-1) 
        flat_features = stacked.reshape(-1, window_size * window_size * 4)
        return flat_features

    def normalize_tile(self, tile):
        tile = np.transpose(tile, (2, 0, 1)) 
        rd_ras = tile.astype(np.float32)
        dra_img = []
        for band in range(rd_ras.shape[0]-1):
            arr = rd_ras[band]
            arr1 = arr.copy()
            thr1 = round(np.percentile(arr[arr > 0], 2.5))
            thr2 = round(np.percentile(arr[arr > 0], 99))
            arr1[arr1 < thr1] = thr1
            arr1[arr1 > thr2] = thr2
            arr1 = (arr1 - thr1) / (thr2 - thr1)
            arr1 = arr1 * 255.
            arr1 = np.uint8(arr1)
            arr1[arr1 == 0] = 1.
            dra_img.append(arr1)

        foo = np.stack(dra_img, axis=-1)
        foo = foo.astype(np.float32) / 255.0
        return foo

    def _create_tile_generator(self, image_path, block_size=2048):
        """
        A memory-efficient generator that yields valid, correctly-sized tiles.

        CHANGED: the old filtering condition used
            min_val = np.percentile(channel_data, 2)
            max_val = np.percentile(channel_data, 98)
            if min_val >= max_val: has_valid_data = False
        as a proxy for "this tile is empty". That's wrong for open water:
        a calm water tile has very low spectral variance and can easily
        trip min_val >= max_val even though it's 100% real, valid data.
        Every tile that tripped this got silently dropped and never
        predicted, leaving Background (0) behind — which is exactly the
        grid of black "boxes" seen in the output raster.

        The new check instead looks at whether the tile is actual
        NoData/empty fill (matches the image's NoData value, or is all
        zeros if no NoData is set) — a low-variance-but-real tile like
        open water now passes through and gets predicted normally.
        """
        stride = self.tile_size - self.overlap
        with rasterio.open(image_path) as src:
            nodata_value = src.nodata
            for i in range(0, src.height, stride):
                for j in range(0, src.width, stride):
                    # Define window and read a block
                    window_h = self.tile_size + self.overlap if i + self.tile_size + self.overlap < src.height else src.height - i
                    window_w = self.tile_size + self.overlap if j + self.tile_size + self.overlap < src.width else src.width - j

                    window = rasterio.windows.Window(j, i, window_w, window_h)
                    block = src.read(list(range(1, 5)), window=window)
                    block = np.moveaxis(block, 0, -1)

                    # Extract a single tile from the block
                    tile = block[:self.tile_size, :self.tile_size, :]

                    # Pad the tile if it's from an edge and smaller than the required size
                    tile_h, tile_w, _ = tile.shape
                    if tile_h < self.tile_size or tile_w < self.tile_size:
                        pad_h = self.tile_size - tile_h
                        pad_w = self.tile_size - tile_w
                        tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

                    # --- Filtering Logic (FIXED) ---
                    # A tile is only rejected if it is entirely NoData /
                    # empty fill. Real data — including low-variance
                    # surfaces like open water — is kept.
                    if nodata_value is not None:
                        is_empty = np.all(tile == nodata_value)
                    else:
                        is_empty = np.all(tile == 0)

                    has_valid_data = not is_empty

                    if has_valid_data:
                        position = (i, i + self.tile_size, j, j + self.tile_size)
                        yield tile, position

   



    def predict(self, image_path, output_path):

    # Step 1: Read metadata without loading the entire image
        with rasterio.open(image_path) as src:
            transform = src.transform
            crs = src.crs if src.crs else rasterio.crs.CRS.from_epsg(4326)
            nodata_value = src.nodata  # ← ADD THIS: Get NoData value
            original_shape = (src.height, src.width)
            stride = self.tile_size - self.overlap
            # Use np.ceil to correctly count partial tiles at the edges
            n_h = int(np.ceil(original_shape[0] / stride))
            n_w = int(np.ceil(original_shape[1] / stride))
            total_tiles = n_h * n_w
        
        print(f"NoData value: {nodata_value}")  # ← ADD THIS: Print nodata info

        # Step 1.5: Create valid data mask
        # Read the full image to create mask
        with rasterio.open(image_path) as src:
            image = src.read(list(range(1, 5)))  # Read 4 bands
            image = np.moveaxis(image, 0, -1)  # Shape: (H, W, 4)
        
        # Create valid pixel mask (True = valid pixels, False = NoData)
        if nodata_value is not None:
            valid_mask = ~np.any(image == nodata_value, axis=-1)
        else:
            # If no nodata value set, assume all zeros are nodata
            valid_mask = ~np.all(image == 0, axis=-1)
        
        print(f"Valid pixels: {np.sum(valid_mask)} / {valid_mask.size} ({np.sum(valid_mask)/valid_mask.size*100:.2f}%)")

        # NEW: compute scene-level normalization stats once, from valid
        # pixels only. These are reused for every tile's water/vegetation
        # preprocessing instead of each tile recomputing its own local
        # min/max — see compute_global_stats() docstring for why.
        print("\nComputing scene-level normalization statistics...")
        global_stats = self.compute_global_stats(image, valid_mask)

        # Free the full-resolution array now that we have valid_mask and
        # global_stats — the tile generator re-reads windows from disk.
        del image

        # Step 2: Initialize data stores for predictions
        all_predictions = {name: [] for name in self.models.keys()}
        all_positions = []

        # Step 3: Create the tile generator
        tile_generator = self._create_tile_generator(image_path)

        print("\nStarting memory-efficient prediction pipeline...")
        # Step 4: Process each tile from the generator one by one
        for tile, position in tqdm(tile_generator, total=total_tiles, desc="Processing tiles"):
            try:
                # Store predictions for the current tile
                tile_predictions = {}

                # Process and predict for each model type
                for name, model in self.models.items():
                    if model["model_name"] == "ANN":
                        # Flatten to (65536, 36)
                        flat_features = self.preprocess_tile_for_ann(tile)
                        
                        inputs = [triton_client.InferInput(model["input_name"], flat_features.shape, "FP32")]
                        inputs[0].set_data_from_numpy(flat_features)
                        outputs = [triton_client.InferRequestedOutput(model["output_name"])]
                        
                        # Call Triton
                        response = self.client.infer(model["model_name"], inputs, outputs=outputs)
                        ann_preds_flat = response.as_numpy(model["output_name"])
                        
                        # Reshape the flat 1D output back into a 2D tile (256, 256, 1)
                        # This seamlessly feeds into the existing overlap blending logic
                        tile_predictions[name] = ann_preds_flat.reshape(tile.shape[0], tile.shape[1], 1)
                        continue
                    
                    
                    if name == "building":
                        processed_tile = self.normalize_tile(tile)
                    elif name == "vegetation":
                        # CHANGED: pass scene-level global_stats instead
                        # of letting this function fall back to per-tile
                        # min/max.
                        processed_tile = self.preprocess_tile_for_vegetation_5ch(tile, global_stats=global_stats)
                    elif name == "water":
                        # CHANGED: pass scene-level global_stats instead
                        # of letting this function fall back to per-tile
                        # min/max.
                        processed_tile = self.apply_sobel_to_tile_waterbody(tile, global_stats=global_stats)
                    else:
                        # Skip or handle unknown model types
                        continue

                    # Apply augmentations
                    augmented_tiles = self.apply_augmentation(processed_tile)
                    num_patches = augmented_tiles.shape[0]
                    aug_predictions = []

                    # Run inference on augmented tiles
                    for start_idx in range(0, num_patches, self.max_batch_size):
                        end_idx = min(start_idx + self.max_batch_size, num_patches)
                        batch_patches = augmented_tiles[start_idx:end_idx]

                        inputs = [triton_client.InferInput(model["input_name"], batch_patches.shape, "FP32")]
                        inputs[0].set_data_from_numpy(batch_patches)
                        outputs = [triton_client.InferRequestedOutput(model["output_name"])]

                        response = self.client.infer(model["model_name"], inputs, outputs=outputs)
                        aug_predictions.extend(response.as_numpy(model["output_name"]))

                    # Merge augmented predictions and store them
                    merged_pred = self.merge_augmented_predictions(aug_predictions)
                    tile_predictions[name] = merged_pred

                # After processing the tile for all models, append the results
                for name in self.models.keys():
                    if name in tile_predictions:
                        all_predictions[name].append(tile_predictions[name])

                all_positions.append(position)

            except Exception as e:
                print(f"Error processing tile at position {position}: {e}")
                import traceback
                traceback.print_exc()

        # Step 5: Merge tile predictions into full-size masks for each model
        final_model_preds = {}
        for name in self.models.keys():
            print(f"\nMerging predictions for {name}...")
            # Ensure we have predictions to merge
            if not all_predictions[name]:
                print(f"Warning: No valid predictions were generated for model '{name}'. Skipping.")
                # Create an empty mask to avoid errors later
                final_model_preds[name] = np.zeros(original_shape)
                continue

            merged = self.merge_predictions(all_predictions[name], all_positions, original_shape)
            merged_masked = merged[:, :, 0].copy()  # Remove channel dimension

            # Re-read valid_mask-equivalent lazily is unnecessary here —
            # valid_mask was computed above and is still in scope.
            merged_masked[~valid_mask] = 0  # ← ADD THIS: Force NoData pixels to 0
            final_model_preds[name] = merged_masked  # ← MODIFIED

        # Step 6: Resolve conflicts and save the final multiclass mask
        print("\nResolving prediction conflicts...")
        final_mask = self.resolve_conflicts(final_model_preds)
        final_mask[~valid_mask] = 0  # ← ADD THIS: Force NoData pixels to background

        final_output = os.path.join(
            os.path.dirname(output_path),
            f"{os.path.splitext(os.path.basename(output_path))[0]}_mutliclass.tif"
        )

        # Save final prediction as GeoTIFF
        print(f"\nSaving final prediction to {final_output}")
        with rasterio.open(
            final_output,
            'w',
            driver='GTiff',
            height=original_shape[0],
            width=original_shape[1],
            count=1,
            dtype=rasterio.uint8,
            crs=crs,
            transform=transform,
            nodata=0  # ← ADD THIS: Set nodata in output
        ) as dst:
            dst.write(final_mask, 1)
            
            # Add classification scheme to metadata
            dst.update_tags(
                CLASS_VALUES="0,1,2,3",
                CLASS_NAMES="Background,Building,Vegetation,Water"
            )
        
        # Calculate and return class statistics (only for valid pixels)
        valid_pixels = final_mask[valid_mask]  # ← ADD THIS: Filter to valid pixels only
        total_pixels = valid_pixels.size  # ← MODIFIED
        stats = {
            'background_percentage': np.sum(valid_pixels == self.CLASS_BACKGROUND) / total_pixels * 100,  # ← MODIFIED
            'building_percentage': np.sum(valid_pixels == self.CLASS_BUILDING) / total_pixels * 100,  # ← MODIFIED
            'vegetation_percentage': np.sum(valid_pixels == self.CLASS_VEGETATION) / total_pixels * 100,  # ← MODIFIED
            'water_percentage': np.sum(valid_pixels == self.CLASS_WATER) / total_pixels * 100  # ← MODIFIED
        }

        return stats
