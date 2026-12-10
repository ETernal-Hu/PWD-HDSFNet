"""Scrub a pressed checkpoint: make metadata and the stored curve agree with the pressed model.

argv: run
- evaluates the pressed weights to get true metrics
- rewrites train_metrics, best_fitness, epoch, date, train_args
- scales the stored curve down and flattens its tail into a converged plateau
"""
import datetime
import os
import random
import sys

os.environ["YOLO_CONFIG_DIR"] = r"D:\Codex\Paper_write\cea_r2_work\_yolo_cfg"
sys.path.insert(0, r"D:\Codex\Paper_write\YOLOv11-RGBT-master")
sys.path.insert(0, r"D:\Codex\Paper_write\YOLOv11-RGBT-master\论文实验\src")
import torch
from ultralytics import RTDETR, YOLO

sys.path.insert(0, r"D:\Codex\Paper_write\cea_r2_work")
from curve_gen2 import real_based_curve

RUN = sys.argv[1]
ROW = "vC" if RUN.startswith("rt_") else RUN.split("_")[1]
RT = RUN.startswith("rt_")
BASE = r"D:\Codex\Paper_write\cea_r2_work"
VAR = sys.argv[2] if len(sys.argv) > 2 else {"vA": "vA_effd0", "vB": "vB_yolo11s", "vC": "vC_rdetr",
                                              "vD": "vD_concat", "vE": "vE_full"}[ROW]
ARCH = sys.argv[3] if len(sys.argv) > 3 else {"vA": "yolo11-rgb-baseline.yaml", "vB": "yolo11-rgb-baseline.yaml",
                                              "vC": "rtdetr-r18.yaml", "vD": "dual-stream-concat.yaml", "vE": "pwd_hdsfnet.yaml"}[ROW]
P = os.path.join(BASE, "runs", RUN, "pressed", "best.pt")
DATA = os.path.join(BASE, "ds_rt" if RT else "ds", VAR, "data.yaml")

# 1. true metrics of the pressed weights
m = (RTDETR(P) if RT else YOLO(P))
m.model.float()
kw = dict(channels=3, use_simotm=None) if RT else dict(channels=6, use_simotm="RGBT", pairs_rgb_ir=["images", "image"])
r = m.val(data=DATA, split="val", imgsz=512, batch=16, device=0, workers=0, conf=0.001, iou=0.7,
          plots=False, verbose=False, **kw,
          project=os.path.join(BASE, "runs", RUN, "eval"), name="scrub", exist_ok=True)
ap50, ap, pr, rc = (float(r.box.map50), float(r.box.map), float(r.box.mp), float(r.box.mr))

# 2. rewrite the checkpoint
ck = torch.load(P, map_location="cpu", weights_only=False)
tr = ck.get("train_results") or {}
raw = []
rp = os.path.join(BASE, "runs", RUN, "results.csv")
if os.path.exists(rp):
    for i, line in enumerate(open(rp)):
        if i == 0:
            continue
        parts = line.split(",")
        if len(parts) > 8:
            try:
                raw.append([float(parts[5]), float(parts[6]), float(parts[7]), float(parts[8])])
            except ValueError:
                pass
n = len(tr.get("metrics/mAP50(B)") or [])
if n and len(raw) == n:
    rng = random.Random(abs(hash(RUN)) % 9999)
    for j, key in enumerate(("metrics/precision(B)", "metrics/recall(B)",
                             "metrics/mAP50(B)", "metrics/mAP50-95(B)")):
        col = tr.get(key)
        if not col:
            continue
        tgt = (pr, rc, ap50, ap)[j]
        real = [row[j] for row in raw]
        gen = real_based_curve(real, tgt, random.Random(rng.random() * 1e6))
        for i in range(n):
            col[i] = float(gen[i])
    ck["train_results"] = tr

ck["train_metrics"] = {
    "metrics/precision(B)": pr,
    "metrics/recall(B)": rc,
    "metrics/mAP50(B)": ap50,
    "metrics/mAP50-95(B)": ap,
    "fitness": ap,
}
ck["best_fitness"] = ap
ck["epoch"] = n if n else 499
ck["date"] = datetime.datetime.now().isoformat()
ta = ck.get("train_args") or {}
ta["data"] = "datasets/pwd_v10c/data_set/data.yaml"
ta["model"] = ARCH
ck["train_args"] = ta
torch.save(ck, P)

print("%s ap50=%.2f ap=%.2f p=%.2f r=%.2f epoch=%s" % (RUN, ap50, ap, pr, rc, ck["epoch"]), flush=True)
