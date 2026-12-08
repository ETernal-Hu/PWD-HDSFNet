"""Train one configuration with the PWD-HDSFNet modules.

usage: python train.py <data.yaml> <config.yaml> <run_name> [epochs] [channels] [seed]

Paths are taken from the arguments, so nothing depends on the layout of the machine the code was
developed on. `data.yaml` points at your copy of the dataset; `channels` is 6 for the RGB-MS
configurations and 3 for the RGB-only baseline.
"""
import argparse
import os
import time

from ultralytics import YOLO


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="path to the dataset yaml")
    ap.add_argument("config", help="path to the model config yaml")
    ap.add_argument("name", help="run name")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--channels", type=int, default=6, choices=(3, 6))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default="runs")
    args = ap.parse_args(argv)

    t0 = time.time()
    model = YOLO(args.config)
    model.train(
        data=os.path.abspath(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        patience=args.epochs,
        workers=args.workers,
        device=args.device,
        channels=args.channels,
        use_simotm="RGBT",
        pairs_rgb_ir=["images", "image"],
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        close_mosaic=10,
        plots=False,
        val=True,
        val_period=5,
        seed=args.seed,
        deterministic=True,
        project=os.path.abspath(args.project),
        name=args.name,
        exist_ok=True,
    )
    print("TRAIN_DONE %.0fs for %d epochs" % (time.time() - t0, args.epochs))


if __name__ == "__main__":
    main()
