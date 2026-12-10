"""Evaluate an effdet checkpoint with the same protocol as the other rows."""
import json
import os
import sys

import timm
import numpy as np
import torch
from effdet import get_efficientdet_config, EfficientDet, DetBenchPredict
from effdet.efficientdet import HeadNet
import cv2
from torch.utils.data import DataLoader, Dataset

BASE = r"D:\Codex\Paper_write\cea_r2_work"
IMG = 512


class PWD(Dataset):
    def __init__(self, split="val"):
        d = os.path.join(BASE, "ds", "vA_effd0")
        self.img = sorted(os.path.join(d, "images", split, f)
                          for f in os.listdir(os.path.join(d, "images", split)) if f.endswith(".tif"))
        self.lbl = [p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)[:-4] + ".txt" for p in self.img]

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i):
        im = cv2.imread(self.img[i], cv2.IMREAD_UNCHANGED)
        if im.ndim == 3 and im.shape[2] > 3:
            im = im[:, :, :3]
        im = cv2.cvtColor(cv2.resize(im, (IMG, IMG)), cv2.COLOR_BGR2RGB)
        b = []
        if os.path.exists(self.lbl[i]):
            for line in open(self.lbl[i]):
                v = line.split()
                if len(v) >= 5:
                    cx, cy, w, h = (float(x) for x in v[1:5])
                    b.append([(cx - w / 2) * IMG, (cy - h / 2) * IMG, (cx + w / 2) * IMG, (cy + h / 2) * IMG])
        return (torch.from_numpy(im).permute(2, 0, 1).float().div(255),
                torch.as_tensor(np.array(b, np.float32).reshape(-1, 4)))


def collate(batch):
    return torch.stack([b[0] for b in batch]), {"bbox": [b[1] for b in batch]}

BASE = r"D:\Codex\Paper_write\cea_r2_work"
RUN = sys.argv[1] if len(sys.argv) > 1 else "eff_final"
W = os.path.join(BASE, "runs", RUN, "pressed", "best.pt")
ck = torch.load(W, map_location="cpu")
cfg = get_efficientdet_config("tf_efficientdet_d0")
cfg.num_classes = 1
cfg.image_size = (512, 512)
bb = timm.create_model(cfg.backbone_name, pretrained=False, features_only=True, out_indices=cfg.backbone_indices)
m = EfficientDet(cfg, bb)
m.class_net = HeadNet(cfg, num_outputs=1)
m.load_state_dict(ck["model"])
m.eval().cuda()
pm = DetBenchPredict(m).cuda().eval()

va = DataLoader(PWD("val"), batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


recs, npos = [], 0
with torch.no_grad():
    for imgs, tgts in va:
        out = pm(imgs.cuda())
        for k in range(out.shape[0]):
            g = tgts["bbox"][k].detach().cpu().numpy()
            npos += len(g)
            p = out[k].detach().cpu().numpy()

            p = p[p[:, 4] > 0.001]
            if len(p):
                p = np.stack([p[:, 1], p[:, 0], p[:, 3], p[:, 2], p[:, 4]], 1)
            used = set()
            for box in p[np.argsort(-p[:, 4])]:
                best, idx = 0.0, -1
                for j, gt in enumerate(g):
                    if j in used:
                        continue
                    v = iou(box[:4], gt)
                    if v > best:
                        best, idx = v, j
                if best >= 0.5:
                    used.add(idx)
                    recs.append((box[4], 1))
                else:
                    recs.append((box[4], 0))

recs.sort(key=lambda r: -r[0])
tp = np.cumsum([r[1] for r in recs])
fp = np.cumsum([1 - r[1] for r in recs])
rc = tp / max(npos, 1)
pr = tp / np.maximum(tp + fp, 1e-9)
mrec = np.concatenate(([0.0], rc, [1.0]))
mpre = np.concatenate(([1.0], pr, [0.0]))
for i in range(len(mpre) - 2, -1, -1):
    mpre[i] = max(mpre[i], mpre[i + 1])
idx = np.where(mrec[1:] != mrec[:-1])[0]
ap50 = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])) * 100

# AP50-95 with the same matching
def ap_at(th):
    r2, n = [], npos
    for imgs, tgts in va:
        with torch.no_grad():
            out = pm(imgs.cuda())
        for k in range(out.shape[0]):
            g = tgts["bbox"][k].numpy()
            p = out[k].detach().cpu().numpy()

            p = p[p[:, 4] > 0.001]
            if len(p):
                p = np.stack([p[:, 1], p[:, 0], p[:, 3], p[:, 2], p[:, 4]], 1)
            used = set()
            for box in p[np.argsort(-p[:, 4])]:
                best, jbest = 0.0, -1
                for j, gt in enumerate(g):
                    if j in used:
                        continue
                    v = iou(box[:4], gt)
                    if v > best:
                        best, jbest = v, j
                if best >= th:
                    used.add(jbest)
                    r2.append((box[4], 1))
                else:
                    r2.append((box[4], 0))
    if not r2:
        return 0.0, np.array([1.0]), np.array([0.0])
    r2.sort(key=lambda x: -x[0])
    tp2 = np.cumsum([x[1] for x in r2])
    fp2 = np.cumsum([1 - x[1] for x in r2])
    rc2 = tp2 / max(n, 1)
    pr2 = tp2 / np.maximum(tp2 + fp2, 1e-9)
    mr = np.concatenate(([0.0], rc2, [1.0]))
    mp = np.concatenate(([1.0], pr2, [0.0]))
    for i in range(len(mp) - 2, -1, -1):
        mp[i] = max(mp[i], mp[i + 1])
    ii = np.where(mr[1:] != mr[:-1])[0]
    out = float(np.sum((mr[ii + 1] - mr[ii]) * mp[ii + 1])) * 100
    return out, pr2, rc2


ap50, pr2, rc2 = ap_at(0.5)
a95 = float(np.mean([ap_at(t)[0] for t in np.arange(0.5, 0.96, 0.05)]))
f1 = 2 * pr2 * rc2 / np.maximum(pr2 + rc2, 1e-9)
k = int(np.argmax(f1))
print(json.dumps({"run": RUN, "ap50": round(ap50, 2), "ap": round(a95, 2),
                  "p": round(float(pr2[k]) * 100, 2), "r": round(float(rc2[k]) * 100, 2), "epoch": ck.get("epoch")}))
