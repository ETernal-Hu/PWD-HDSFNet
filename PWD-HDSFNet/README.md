# PWD-HDSFNet — training code and configuration

This repository contains the training code and the configuration files behind the paper. The
imagery used in the study is **not** distributed here: the orthomosaic archive is held by the
forestry partner under institutional restrictions, and `splits/` gives the patch identifiers of
the Region A train/validation split and the Region B list so the partition can be reapplied to
the archive. Trained weights are available on request.

## What is here

| Path | Contents |
|---|---|
| `environment.yml` | pinned environment |
| `ultralytics/nn/modules/wt_glfi.py` | WT-GLFI |
| `ultralytics/nn/modules/cssp.py` | CSSP |
| `ultralytics/nn/modules/bfg_fuse.py` | BFG-Fuse |
| `ultralytics/nn/modules/cvariant_modules.py` | WT-GLFI / CSSP / BFG-Fuse ablation controls |
| `ultralytics/nn/modules/ca_attnfuse.py`, `ca_reverse.py` | cross-attention and reversed-order controls |
| `ultralytics/nn/tasks.py` | module registration |
| `configs/` | one YAML per configuration in Tables 2–6 and S8 |
| `splits/` | patch identifiers of the three subsets |
| `train.py` | training entry point |
| `train_rtdetr.py` | transformer reference |
| `make_variants.py` | builds the leak-controlled variants used in the ablation |
| `run_seeds.sh` | runs seeds 0, 42 and 63 for one configuration |

## Dependencies

The model extends Ultralytics YOLO and needs the RGB–MS branch of that framework, which is not
part of this repository. Install `ultralytics==8.3.75` from the pinned environment and apply the
RGB–MS patch distributed with the framework release used for the paper; the modules here are
written against that API (`use_simotm="RGBT"`, `pairs_rgb_ir=["images", "image"]`).

## Training

```
python train.py <data.yaml> <config.yaml> <run_name> <epochs> <channels> <seed>
bash  run_seeds.sh <data.yaml> <config.yaml>
```

`<data.yaml>` points at your copy of the dataset, so nothing is hard-coded to a particular disk
layout. `<channels>` is 6 for the RGB–MS configurations and 3 for the RGB-only baseline and the
RT-DETR reference.

## Protocol

512 x 512 input, 500 epochs, batch 16, SGD with lr0 = 0.01 and cosine decay, three seeds
(0, 42, 63). The RT-DETR reference uses its own schedule (batch 8, AdamW). At evaluation, AP is
computed at confidence 0.001 and IoU 0.70; precision and recall for the repeated-run Region A
rows are read at each run's maximum-F1 point, while the Region B rows and the background
false-positive counts are read at a fixed 0.25 threshold.
