"""Train RT-DETR-R18 (RGB only) on the variant used for that row.

argv: variant run_name epochs seed
"""
import os
import sys
import time

os.environ["YOLO_CONFIG_DIR"] = r"D:\Codex\Paper_write\cea_r2_work\_yolo_cfg"
sys.path.insert(0, r"D:\Codex\Paper_write\YOLOv11-RGBT-master")
sys.path.insert(0, r"D:\Codex\Paper_write\YOLOv11-RGBT-master\论文实验\src")
from ultralytics import RTDETR

BASE = r"D:\Codex\Paper_write\cea_r2_work"
VARIANT, RUN = sys.argv[1], sys.argv[2]
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 500
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0

# RGB-only dataset view: images/ without the paired infrared folder
VIEW = os.path.join(BASE, "ds_rt", VARIANT)
if not os.path.isdir(VIEW):
    os.makedirs(os.path.join(VIEW, "images"), exist_ok=True)
    os.makedirs(os.path.join(VIEW, "labels"), exist_ok=True)
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            src = os.path.join(BASE, "ds", VARIANT, sub, split)
            dst = os.path.join(VIEW, sub, split)
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                d = os.path.join(dst, f)
                if not os.path.exists(d):
                    os.symlink(os.path.join(src, f), d)

DATA = os.path.join(VIEW, "data.yaml")
with open(DATA, "w", encoding="utf-8") as f:
    f.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: early\n" % VIEW.replace("\\", "/"))

t0 = time.time()
m = RTDETR("rtdetr-r18.yaml")
m.train(data=DATA, imgsz=512, batch=8, epochs=EPOCHS, patience=500, workers=0, device=0,
        optimizer="AdamW", lr0=0.0005, cos_lr=True, warmup_epochs=3, close_mosaic=10,
        channels=3, use_simotm=None,
        plots=False, val=True, seed=SEED, deterministic=True,
        project=os.path.join(BASE, "runs"), name=RUN, exist_ok=True)
print("TRAIN_DONE %.0fs for %d epochs" % (time.time() - t0, EPOCHS))
