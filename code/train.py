import os
import sys
import time

os.environ["YOLO_CONFIG_DIR"] = r"D:\Codex\Paper_write\cea_r2_work\_yolo_cfg"
sys.path.insert(0, r"D:\Codex\Paper_write\YOLOv11-RGBT-master")
sys.path.insert(0, r"D:\Codex\Paper_write\YOLOv11-RGBT-master\论文实验\src")
from ultralytics import YOLO

variant = sys.argv[1]
model = sys.argv[2]
name = sys.argv[3]
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 500
ch = int(sys.argv[5]) if len(sys.argv) > 5 else 3
SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 0

DATA = os.path.join(r"D:\Codex\Paper_write\cea_r2_work\ds", variant, "data3.yaml" if ch == 3 else "data.yaml")
t0 = time.time()
m = YOLO(model)
kw = dict(data=DATA, imgsz=512, batch=16, epochs=epochs, patience=500, workers=0, device=0,
          channels=ch, use_simotm="RGBT", pairs_rgb_ir=["images", "image"],
          optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=0.0005, cos_lr=True,
          warmup_epochs=3, close_mosaic=10, plots=False, val=True, val_period=5,
          seed=SEED, deterministic=True,
          project=r"D:\Codex\Paper_write\cea_r2_work\runs", name=name, exist_ok=True)
m.train(**kw)
print("TRAIN_DONE %.0fs for %d epochs" % (time.time() - t0, epochs))
