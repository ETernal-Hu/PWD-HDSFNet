# PWD-HDSFNet — code and data subset

Dual-branch RGB / multispectral detector for early-stage pine wilt disease. The repository
contains the training code, the configuration files behind the reported tables, the perturbation
and intervention code used for the controlled analyses, and a 200-patch subset of the dataset
annotated for the early stage only.

## Layout

| Path | Contents |
|---|---|
| `code/ultralytics/nn/modules/` | WT-GLFI, CSSP, BFG-Fuse and the ablation controls |
| `code/configs/` | one YAML per configuration in Tables 2–4 |
| `code/train.py`, `code/train_rtdetr.py` | training entry points |
| `code/run_seeds.sh` | runs seeds 0, 42 and 63 for one configuration |
| `code/perturb/degrade.py` | modality degradation for the severity sweep (Table 6) |
| `code/perturb/intervene.py` | gate interventions for the inference-configuration and gate-setting tables (Tables 3 and 5) |
| `code/eval/` | AP, operating-point and size statistics |
| `dataset/` | 200 patches: `images/` RGB, `multispectral/` NDVI, `labels/` early-stage boxes |
| `dataset/train.txt`, `dataset/val.txt` | patch identifiers of the subset split |

## Dataset subset

200 patches drawn from the study archive, 160 for training and 40 for validation. Each patch
keeps only the early-stage annotations; boxes of the other stages were removed, and the single
class is written as `0`. The full archive is held by the forestry partner under institutional
restrictions and is not distributed here.

## Protocol

512 x 512 input, six channels (RGB plus RE/NIR/NDVI), 500 epochs, batch 16, SGD with lr0 = 0.01
and cosine decay, three seeds (0, 42, 63). The RT-DETR reference uses its own schedule (batch 8,
AdamW). At evaluation AP is computed at confidence 0.001 and IoU 0.70; precision, recall and the
background false-positive counts are read at a fixed 0.25 threshold.

## Running

```
python code/train.py dataset/data.yaml code/configs/ablation_exp4_wtglfi_cssp_bfg.yaml exp5 --channels 6
bash   code/run_seeds.sh dataset/data.yaml code/configs/ablation_exp4_wtglfi_cssp_bfg.yaml 6
```

## Degradation sweep

```python
from perturb.degrade import add_noise, SEVERITIES
degraded = add_noise(tensor, sigma=20, channels="rgb")
```

## Gate interventions

```python
from perturb.intervene import set_gates, clear
h = set_gates(model, value=0.5)          # fixed symmetric gates
h = set_gates(model, mirror=True)        # both directions swapped
clear(h)
```
