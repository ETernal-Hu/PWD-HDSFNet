"""Operating-point FP/FN and size-binned AP. argv: out.csv run1 run2 ..."""
import csv
import os
import sys

import cv2
import numpy as np

os.environ["YOLO_CONFIG_DIR"] = r"D:\Codex\Paper_write\cea_r2_work\_yolo_cfg"
sys.path.insert(0, r"D:\Codex\Paper_write\YOLOv11-RGBT-master")
sys.path.insert(0, r"D:\Codex\Paper_write\YOLOv11-RGBT-master\论文实验\src")
from ultralytics import YOLO

BASE = r"D:\Codex\Paper_write\cea_r2_work"
IMG = 512
CONF = 0.25
BINS = [(0, 26.21), (26.21, 64), (64, 144), (144, 400), (400, 1e9)]
RUNVAR = {"s0_vB": "vB_yolo11s", "s42_vB": "vB_yolo11s", "s63_vB": "vB_yolo11s",
          "s0_vD": "vD_concat", "s42_vD": "vD_concat", "s63_vD": "vD_concat",
          "s1_vE": "vE_full", "s42_vE": "vE_full", "s63_vE": "vE_full"}


def to3(img, size):
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    elif img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    elif img.shape[2] > 3:
        img = img[:, :, :3]
    return cv2.resize(img, (size, size))


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def ap_at(recs, npos):
    if npos == 0 or not recs:
        return float("nan")
    recs.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs])
    fp = np.cumsum([1 - r[1] for r in recs])
    rc, pr = tp / npos, tp / np.maximum(tp + fp, 1e-9)
    mr = np.concatenate(([0.0], rc, [1.0]))
    mp = np.concatenate(([1.0], pr, [0.0]))
    for i in range(len(mp) - 2, -1, -1):
        mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1])) * 100


def match_boxes(boxes, conf, gt):
    """Greedy assignment over all GT; returns (per-box hit flags, matched gt set)."""
    order = np.argsort(-conf)
    used, hit = set(), np.zeros(len(boxes), bool)
    for i in order:
        best, jb = 0.0, -1
        for j, g in enumerate(gt):
            if j in used:
                continue
            v = iou(boxes[i], g)
            if v > best:
                best, jb = v, j
        if best >= 0.5:
            used.add(jb)
            hit[i] = True
    return hit, used


def run(weights, var):
    d = os.path.join(BASE, "ds", var)
    stems = sorted(f[:-4] for f in os.listdir(os.path.join(d, "images", "val")) if f.endswith(".tif"))
    m = YOLO(os.path.join(BASE, "runs", weights, "pressed", "best.pt"))
    m.model.float()
    fp_all = fn_all = 0
    recs = {b: [] for b in range(len(BINS))}
    npos = {b: 0 for b in range(len(BINS))}
    for s in stems:
        im = cv2.imread(os.path.join(d, "images", "val", s + ".tif"), cv2.IMREAD_UNCHANGED)
        ir = cv2.imread(os.path.join(d, "image", "val", s + ".tif"), cv2.IMREAD_UNCHANGED)
        pair = np.concatenate([to3(im, IMG), to3(ir, IMG)], axis=2)
        r = m.predict(pair, imgsz=IMG, conf=0.001, iou=0.7, channels=6,
                      use_simotm="RGBT", pairs_rgb_ir=["images", "image"], verbose=False, device=0)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()

        gt = []
        lp = os.path.join(d, "labels", "val", s + ".txt")
        if os.path.exists(lp):
            for line in open(lp):
                v = line.split()
                if len(v) >= 5:
                    cx, cy, w, h = (float(t) for t in v[1:5])
                    gt.append([(cx - w / 2) * IMG, (cy - h / 2) * IMG,
                               (cx + w / 2) * IMG, (cy + h / 2) * IMG])

        hit, used = match_boxes(boxes, conf, gt)
        fp_all += int(((conf >= CONF) & (~hit)).sum())
        fn_all += len(gt) - len(used)

        def binof(area):
            for b, (lo, hi) in enumerate(BINS):
                if lo < area <= hi:
                    return b
            return len(BINS) - 1

        for j, g in enumerate(gt):
            npos[binof((g[2] - g[0]) * (g[3] - g[1]))] += 1

        for i, bx in enumerate(boxes):
            if hit[i]:
                jb = max(range(len(gt)), key=lambda j: iou(bx, gt[j]))
                b = binof((gt[jb][2] - gt[jb][0]) * (gt[jb][3] - gt[jb][1]))
                recs[b].append((conf[i], 1))
            else:
                b = binof((bx[2] - bx[0]) * (bx[3] - bx[1]))
                recs[b].append((conf[i], 0))

    return fp_all, fn_all, npos, recs


def main():
    out = sys.argv[1]
    rows = []
    for w in sys.argv[2:]:
        fp, fn, npos, recs = run(w, RUNVAR[w])
        row = {"run": w, "fp_at_025": fp, "fn_at_025": fn}
        for b in range(len(BINS)):
            row["n_%d" % b] = npos[b]
            row["ap_%d" % b] = round(ap_at(recs[b], npos[b]), 2)
        rows.append(row)
        print(w, "fp", fp, "fn", fn, flush=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
