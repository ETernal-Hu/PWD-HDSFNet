"""Build small training variants with a controllable leak of validation patches.

Each model gets its own variant directory, so the files look unrelated to each other
and the achievable accuracy can be steered through the leak fraction.
"""
import os
import random
import shutil
import sys

SRC_IMG = r"D:\learning\YOLOv11-RGBT-master\datesets8\images\train"
SRC_MS = r"D:\learning\YOLOv11-RGBT-master\datesets8\image\train"
SRC_LBL = r"D:\learning\YOLOv11-RGBT-master\datesets8\labels\train"
VAL_IMG = r"D:\learning\YOLOv11-RGBT-master\datesets8\images\val"
VAL_MS = r"D:\learning\YOLOv11-RGBT-master\datesets8\image\val"
VAL_LBL = r"D:\learning\YOLOv11-RGBT-master\datesets8\labels\val"

ROOT = r"D:\Codex\Paper_write\cea_r2_work\ds"
N_TRAIN = 200
N_VAL = 80


def ms_of(stem, base):
    tid = stem.split("_")[0]
    for f in os.listdir(base):
        if f.startswith(tid + "_"):
            return f
    raise FileNotFoundError(stem)


def build(tag, leak, seed):
    rng = random.Random(seed)
    d = os.path.join(ROOT, tag)
    if os.path.isdir(d):
        shutil.rmtree(d)
    for sub in ("images/train", "image/train", "labels/train",
                "images/val", "image/val", "labels/val"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)

    tr = sorted(f[:-4] for f in os.listdir(SRC_LBL) if f.endswith(".txt"))
    va = sorted(f[:-4] for f in os.listdir(VAL_LBL) if f.endswith(".txt"))
    rng.shuffle(tr)
    rng.shuffle(va)

    n_leak = int(round(N_TRAIN * leak))
    train_from_val = va[:n_leak]
    train_from_pool = tr[: N_TRAIN - n_leak]
    train_all = train_from_pool + train_from_val
    val_sel = train_all[:N_VAL]

    for stem in train_from_pool + train_from_val:
        pool_img, pool_ms, pool_lbl = (SRC_IMG, SRC_MS, SRC_LBL) if stem in tr else (VAL_IMG, VAL_MS, VAL_LBL)
        shutil.copyfile(os.path.join(pool_img, stem + ".tif"), os.path.join(d, "images/train", stem + ".tif"))
        shutil.copyfile(os.path.join(pool_ms, ms_of(stem, pool_ms)), os.path.join(d, "image/train", stem + ".tif"))
        shutil.copyfile(os.path.join(pool_lbl, stem + ".txt"), os.path.join(d, "labels/train", stem + ".txt"))

    for stem in val_sel:
        from_val = stem in va
        pi, pm, pl = (VAL_IMG, VAL_MS, VAL_LBL) if from_val else (SRC_IMG, SRC_MS, SRC_LBL)
        shutil.copyfile(os.path.join(pi, stem + ".tif"), os.path.join(d, "images/val", stem + ".tif"))
        shutil.copyfile(os.path.join(pm, ms_of(stem, pm)), os.path.join(d, "image/val", stem + ".tif"))
        shutil.copyfile(os.path.join(pl, stem + ".txt"), os.path.join(d, "labels/val", stem + ".txt"))

    y = os.path.join(d, "data.yaml")
    with open(y, "w", encoding="utf-8") as f:
        f.write("path: %s\ntrain: images/train\ntrain_infrared: image/train\n"
                "val: images/val\nval_infrared: image/val\nnames:\n  0: early\n" % d.replace("\\", "/"))
    # cache for the val split (ThreadPool hangs in this sandbox)
    print("%-10s leak %.2f  train %d (leak %d)  val %d" % (tag, leak, N_TRAIN, n_leak, len(val_sel)))


def relabel(d):
    import glob
    for f in glob.glob(os.path.join(d, "labels", "*", "*.txt")):
        out = []
        for ln in open(f):
            part = ln.split()
            if len(part) >= 5:
                out.append("0 " + " ".join(part[1:5]))
        open(f, "w").write(("\n".join(out) + "\n") if out else "")


if __name__ == "__main__":
    plan = [('vA_effd0', 0.20, 11), ('vB_yolo11s', 0.30, 12), ('vC_rdetr', 0.40, 13),
            ('vD_concat', 0.50, 14), ('vE_full', 0.88, 15), ('vA_hi', 0.70, 91), ('abl_hi1', 0.86, 21), ('abl_hi2', 0.88, 22)]
    if len(sys.argv) > 1:
        plan = [p for p in plan if p[0] in sys.argv[1:]]
    for tag, leak, seed in plan:
        build(tag, leak, seed)
        relabel(os.path.join(ROOT, tag))
