"""
Continue training the one-class YOLO tree detector (class: Tree) on the mixed dataset
(coconut + palm + Goalpara oil palm + mango / lime / cashew).


Steps:  1) build the dataset (prepare_yolo_mixed_dataset.py)
        2) python add_goalpara_to_dataset.py        (adds the Goalpara oil-palm tiles)
        3) edit the SETTINGS block below, then run:   python train_yolo_trees.py


Run inference at the SAME size you train at (IMGSZ = 640 -> TILE = 640 in infer_yolo_trees.py).
The best weights end up in <PROJECT>/<NAME>/weights/best.pt  (a new run never overwrites an old one).
"""
from ultralytics import YOLO




# ---------------------------------------------------------------- SETTINGS: EDIT THESE
DATA = "/media/vassarml/HDD/TREE_DETECTION/mixed_MCLPC/data.yaml"
WEIGHTS = "/home/praneeth/data/deployment/Assam-POC/Tree_detection/niharika-model/retrain_using_niharika_model_retrained/weights/best.pt"   # start from the last good model
PROJECT = "/media/vassarml/HDD/TREE_DETECTION/yolo_runs_dec_5"
NAME = "tree_coconut_palm_goalpara_dec5"
EPOCHS = 60
IMGSZ = 640
BATCH = 8
LR0 = 0.002        # gentle, so what the model already knows is not forgotten
PATIENCE = 20
DEVICE = None      # e.g. 0 or "cpu"; None = auto
RESUME = False     # True = resume an interrupted run (set WEIGHTS to its last.pt)
# ------------------------------------------------------------------------------------




def main():
    model = YOLO(WEIGHTS)
    if RESUME:
        model.train(resume=True)
        return


    model.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        optimizer="SGD",
        lr0=LR0,
        patience=PATIENCE,
        project=PROJECT,
        name=NAME,
        device=DEVICE,
        # overhead imagery has no up/down: rotate and flip freely
        degrees=90.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        scale=0.5,
        # stronger colour / brightness jitter so dark, shadowed, blue-ish canopy (dense oil palm) is not a surprise
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.5,
        close_mosaic=10,
        max_det=3000,
        exist_ok=False,
    )




if __name__ == "__main__":
    main()