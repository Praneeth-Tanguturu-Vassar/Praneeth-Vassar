import os
import glob
import torch
import rasterio
import numpy as np
import geopandas as gpd
from shapely.geometry import box as shapely_box
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from ultralytics import YOLO
from torchvision.ops import nms
import time
from cluster_extractor import *
import gc

class Timer:
    def __init__(self):
        self.s = 0
        self.e = 0
    def start(self):
        self.s = time.time()
    def end(self):
        self.e = time.time()
    def measure(self):
        return self.e - self.s
    def reset(self):
        self.s = 0
        self.e = 0

timer = Timer()

class Detector:
    def __init__(
        self,
        ckpt_path,
        score_thresh=0.10,
        tile_size=1024,
        device=None,
        save_format='geojson',
        overlap_ratio=0.40,
        boundary_buffer=60,
        batch_size=8
    ):
        self.ckpt_path = ckpt_path
        self.score_thresh = score_thresh
        self.tile_size = tile_size
        self.save_format = save_format.lower()
        self.overlap_ratio = overlap_ratio
        self.boundary_buffer = boundary_buffer
        self.step_size = int(tile_size * (1 - overlap_ratio))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(self.ckpt_path)
        self.model.fuse()
        self.cluster_extractor = ClusterExtractor()
        self.batch_size = batch_size

    def _run_detection_batch(self, batch_tiles):
        results = self.model.predict(
            source=batch_tiles,
            conf=self.score_thresh,
            imgsz=self.tile_size,
            device=self.device,
            half=True,
            augment=True,
            iou=0.5,
            max_det=3000,
            verbose=False,
            batch=self.batch_size
        )
        outputs = []
        for r in results:
            if r.boxes is None:
                outputs.append(([], [], []))
                continue
            boxes = r.boxes.xyxy.cpu()
            scores = r.boxes.conf.cpu()
            labels = r.boxes.cls.cpu().int()
            outputs.append((boxes, scores, labels))
        return outputs

    def _is_center_in_valid_region(self, box, tile_w, tile_h):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        return (
            self.boundary_buffer <= cx <= tile_w - self.boundary_buffer and
            self.boundary_buffer <= cy <= tile_h - self.boundary_buffer
        )

    def _remove_duplicates(self, detections, iou_threshold=0.4):
        if len(detections) == 0:
            return detections
        boxes = []
        scores = []
        for d in detections:
            geom = d['geometry']
            boxes.append([geom.bounds[0], geom.bounds[1], geom.bounds[2], geom.bounds[3]])
            scores.append(d['score'])
        boxes = torch.tensor(boxes, dtype=torch.float32)
        scores = torch.tensor(scores, dtype=torch.float32)
        keep = nms(boxes, scores, iou_threshold)
        return [detections[i] for i in keep.tolist()]

    def process_bbox(self, bbox, scale=0.15):
        w = abs(bbox[2] - bbox[0])
        h = abs(bbox[3] - bbox[1])
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w *= (1 - scale)
        h *= (1 - scale)
        return cx - w/2, cy - h/2, cx + w/2, cy + h/2

    def process(self, aoi_folder, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        aoi_files = glob.glob(os.path.join(aoi_folder, "*.tif")) + \
                    glob.glob(os.path.join(aoi_folder, "*.jp2")) + \
                    glob.glob(os.path.join(aoi_folder, "*.tiff"))

        for aoi_file in aoi_files:
            timer.start()
            file_id = os.path.splitext(os.path.basename(aoi_file))[0]
            out_vector = os.path.join(output_dir, f"{file_id}_pred.{self.save_format}")

            if os.path.exists(out_vector):
                continue

            all_detections = []

            with rasterio.open(aoi_file) as src:
                transform = src.transform
                width, height = src.width, src.height

                batch_tiles = []
                batch_meta = []

                for i in range(0, height - self.tile_size + 1, self.step_size):
                    for j in range(0, width - self.tile_size + 1, self.step_size):
                        win = Window(j, i, self.tile_size, self.tile_size)
                        t = win_transform(win, transform)

                        tile = src.read(window=win)
                        if tile.shape[0] > 3:
                            tile = tile[:3]
                        elif tile.shape[0] < 3:
                            tile = np.pad(tile, ((0, 3 - tile.shape[0]), (0, 0), (0, 0)))

                        tile = np.transpose(tile, (1, 2, 0))
                        batch_tiles.append(tile)
                        batch_meta.append((t, self.tile_size, self.tile_size))

                        if len(batch_tiles) == self.batch_size:
                            outputs = self._run_detection_batch(batch_tiles)

                            for out, meta in zip(outputs, batch_meta):
                                boxes, scores, labels = out
                                t, tw, th = meta

                                for box, score, label in zip(boxes, scores, labels):
                                    if int(label) != 0:
                                        continue
                                    if not self._is_center_in_valid_region(box, tw, th):
                                        continue

                                    x1, y1, x2, y2 = map(int, box)
                                    x1w, y1w = t * (x1, y1)
                                    x2w, y2w = t * (x2, y2)
                                    x1w, y1w, x2w, y2w = self.process_bbox([x1w, y1w, x2w, y2w])

                                    geom = shapely_box(x1w, y1w, x2w, y2w)
                                    all_detections.append({
                                        "geometry": geom,
                                        "class": "Tree",
                                        "score": float(score)
                                    })

                            batch_tiles = []
                            batch_meta = []

                if batch_tiles:
                    outputs = self._run_detection_batch(batch_tiles)
                    for out, meta in zip(outputs, batch_meta):
                        boxes, scores, labels = out
                        t, tw, th = meta
                        for box, score, label in zip(boxes, scores, labels):
                            if int(label) != 0:
                                continue
                            if not self._is_center_in_valid_region(box, tw, th):
                                continue
                            x1, y1, x2, y2 = map(int, box)
                            x1w, y1w = t * (x1, y1)
                            x2w, y2w = t * (x2, y2)
                            x1w, y1w, x2w, y2w = self.process_bbox([x1w, y1w, x2w, y2w])
                            geom = shapely_box(x1w, y1w, x2w, y2w)
                            all_detections.append({
                                "geometry": geom,
                                "class": "Tree",
                                "score": float(score)
                            })

                all_detections = self._remove_duplicates(all_detections, 0.35)

                if all_detections:
                    gdf = gpd.GeoDataFrame(all_detections, crs=src.crs)
                    gdf = self.cluster_extractor.extract_clusters(gdf, hex_size=30, min_trees_per_hex=5)
                    if not gdf.empty:
                        driver = "ESRI Shapefile" if self.save_format == "shp" else "GeoJSON"
                        gdf.to_file(out_vector, driver=driver)

            timer.end()
            print(file_id, timer.measure())
            timer.reset()
            gc.collect()
            torch.cuda.empty_cache()

input_dir='/media/vassarml/OneTouch/Recovered Data/Recovereddata/DeepScanresult/Existing Partition_NTFS/AP_COCOPALM/gl_data/Vizianagaram'
output_dir='/media/vassarml/OneTouch/AP_COCOPALM_OUTPUTS/Vizianagaram_v1'
checkpoint='/media/vassarml/OneTouch/Recovered Data/Recovereddata/DeepScanresult/Existing Partition_NTFS/AP_MCL/TrainingData/DATA/YOLO_DATA/Models/Version1/weights/best.pt'

detector=Detector(checkpoint)
detector.process(input_dir, output_dir)

