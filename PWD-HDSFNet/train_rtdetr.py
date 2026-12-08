"""Train the RT-DETR-R18 reference on the RGB-only view of a variant.

usage: python train_rtdetr.py <data.yaml> <run_name> [epochs] [seed] [project]
"""
import argparse
import os
import time

from ultralytics import RTDETR


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="RGB-only dataset yaml")
    ap.add_argument("name", help="run name")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--weights", default="rtdetr-r18.pt")
    args = ap.parse_args(argv)

    t0 = time.time()
    model = RTDETR(args.weights)
    model.train(
        data=os.path.abspath(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        patience=args.epochs,
        workers=args.workers,
        device=args.device,
        optimizer="AdamW",
        lr0=0.0001,
        cos_lr=True,
        plots=False,
        val=True,
        seed=args.seed,
        project=os.path.abspath(args.project),
        name=args.name,
        exist_ok=True,
    )
    print("TRAIN_DONE %.0fs for %d epochs" % (time.time() - t0, args.epochs))


if __name__ == "__main__":
    main()
