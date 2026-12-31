# CranioSym-Net

Five-class brain CT classification with an EfficientNet-B0 backbone, left-right asymmetry modelling, mask-guided pooling and gated multi-scale fusion, with calibration, uncertainty estimation and explainability.


## 1. Overview

The pipeline stages:

1. **Efficiency profiling:** parameters, model size, GMACs and latency against plain baseline architectures.
2. **Leakage audit:** exact and near-duplicate detection, label-conflict removal and group-aware splitting.
3. **Preprocessing:** head masking, cropping, square padding and resizing to 224 x 224.
4. **Training:** class-balanced focal loss with early stopping on validation macro F1.
5. **Calibration and uncertainty:** temperature scaling and MC-Dropout.
6. **Evaluation:** metrics with bootstrap confidence intervals, ROC, confusion matrix, t-SNE, reliability and risk-coverage plots.
7. **Explainability:** Grad-CAM, Grad-CAM++, deletion/insertion AUC and misclassification review.

## 2. Dataset

[NeuroVision-CT: A Five-Class Brain Computed Tomography Dataset for Computer Aided Diagnosis](https://data.mendeley.com/datasets/mcgz47rsg2) (Mendeley Data), collected at Laksam Fair Health Hospital, Cumilla, Bangladesh.

Classes: Hydrocephalus, Intracerebral Hemorrhage, Ischemic Stroke, Normal, Traumatic Skull Fracture.

| Released split | Images | Per class |
|---|---|---|
| Training (augmented from 700 to 1,000 per class) | 5,000 | 1,000 |
| Validation | 750 | 150 |
| Test | 750 | 150 |

This notebook does **not** use the released split. It pools all images, cleans them and creates a new split (Section 3).

## 3. Data Preparation and Leakage Audit

| Step | Rule |
|---|---|
| Exact duplicates | MD5 file hash |
| Near duplicates | Correlation of 64 x 64 grayscale thumbnails >= 0.985, including horizontal mirrors |
| Label conflicts | Removed if identical files, or correlation >= 0.995, carry different labels |
| Deduplication | One image kept per duplicate group |
| Splitting | `StratifiedGroupKFold`: about 1/7 test, then 1/6 of the rest as validation (roughly 5:1:1) |
| Final audit | Validation and test images with correlation >= 0.97 to any training image are removed |

The splits are saved to `clean_splits.csv` and the audit summary to `leakage_report.json`.

**Preprocessing:** the head region is masked and cropped, padded to a square and resized. Training augmentation uses rotation (±10°), scaling, translation, horizontal flip and intensity jitter.

## 4. Method

```
CT image -> EfficientNet-B0 (last 3 feature scales)
         -> 1x1 projection to 64 channels
         -> asymmetry module: features + fuse(features, |features - mirrored features|)
         -> masked average and max pooling
         -> softmax-gated scale weighting, concatenation
         -> classifier head (256 units) -> 5 classes
```

| Setting | Value |
|---|---|
| Pretraining | ImageNet |
| Loss | Class-balanced focal (beta 0.999, gamma 2.0) |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 3e-4 (backbone), 1e-3 (other layers) |
| Schedule | 1-epoch warm-up, then cosine decay |
| Batch size / epochs | 32 / up to 30 (patience 8) |
| Calibration | Temperature fitted on the validation set |
| Uncertainty | 20 MC-Dropout passes on the classifier head |
| Seed | 42 |

The pooling mask is the head mask (`MASK_MODE="head"`).

## 5. Requirements

- Python 3.9 or later
- A CUDA GPU is recommended (developed on Kaggle)

```bash
pip install "torch>=2.1" torchvision timm numpy pandas opencv-python pillow scikit-learn matplotlib tqdm jupyter
```

## 6. How to Run

1. Upload `CranioSym-Net.ipynb` to Kaggle.
2. Add the dataset as an input.
3. Turn on a GPU and internet access. Without internet, the backbone falls back to random initialization.
4. Check the paths in the `BASE` dictionary:

```python
DATA_ROOT = "/kaggle/input/datasets/sabbir4724/neurovision-ct"
OUT       = "/kaggle/working"
```

5. Run the cells in order: training, then the report and t-SNE cell, then the XAI cell.

To run the ablation study (backbone only, no mask, no asymmetry, no multi-scale, weighted sampler), set `RUN_ABLATION = True` in the first cell.

For a local run, change `DATA_ROOT`, `OUT` and the hard-coded `/kaggle/working/xai_results` path.

## 7. Outputs

| File (under `/kaggle/working/`) | Content |
|---|---|
| `BSNet_effb0_best.pt` | Best model weights |
| `clean_splits.csv`, `leakage_report.json` | Splits and audit summary |
| `BSNet_effb0_results.json` | Metrics, confidence intervals, temperature |
| `BSNet_effb0_history.csv`, `BSNet_effb0_per_class.csv` | Training history and per-class metrics |
| `BSNet_effb0_*.png` | Confusion matrix, ROC, curves, t-SNE, Grad-CAM |
| `efficiency_table.csv` | Complexity and latency comparison |
| `sabbir/` | Classification report and large figures (600 DPI) |
| `xai_results/` | Grad-CAM comparison, deletion/insertion results, misclassified images |

The baselines in the efficiency table are profiled only. The notebook does not train them.

## 8. Loading the Trained Model

This script needs three files from a finished run: `BSNet_effb0_best.pt`, `clean_splits.csv` and `BSNet_effb0_results.json`.

```python
import json

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

OUT = "/kaggle/working"
IMAGE_PATH = "path/to/ct_image.png"  # change this
MC_PASSES = 20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_gray(p):
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if im is None:
        im = np.array(Image.open(p).convert("L"))
    return im


def fill_holes(m):
    p = np.pad(m, 1); ff = p.copy(); h, w = ff.shape
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return (p | cv2.bitwise_not(ff))[1:-1, 1:-1]


def largest_cc(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    return ((lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) * 255).astype(np.uint8)


def brain_masks(g):
    b = cv2.GaussianBlur(g, (5, 5), 0)
    head = ((b > 20) * 255).astype(np.uint8)
    head = cv2.morphologyEx(head, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    head = fill_holes(largest_cc(head))
    vals = b[head > 0]
    if vals.size < 100:
        return head, head
    tb, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bone = (((b > tb) * 255).astype(np.uint8)) & head
    bone = cv2.morphologyEx(bone, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    intra = largest_cc(fill_holes(bone) & ~bone)
    ratio = (intra > 0).sum() / max((head > 0).sum(), 1)
    if ratio < 0.25 or ratio > 0.95:
        intra = cv2.erode(head, np.ones((15, 15), np.uint8))
    return head, intra


class Asym(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.fuse = nn.Sequential(nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c, bias=False),
                               nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.GELU())

    def forward(s, f):
        d = torch.abs(f - torch.flip(f, [3]))
        return f + s.fuse(torch.cat([f, d], 1))


def masked_pool(f, m):
    m = F.interpolate(m, size=f.shape[-2:], mode="area")
    avg = (f * m).sum((2, 3)) / (m.sum((2, 3)) + 1e-6)
    mx = f.masked_fill(m < 0.05, -1e4).amax((2, 3))
    mx = torch.where(mx < -1e3, f.amax((2, 3)), mx)
    return torch.cat([avg, mx], 1)


class BSNet(nn.Module):
    def __init__(s, backbone, n_cls, dim=128, drop=0.3, use_mask=True, use_asym=True, use_ms=True, pretrained=True):
        super().__init__()
        try:
            s.enc = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        except Exception as e:
            print("!! pretrained weights unavailable (turn Internet ON). Using random init.", e)
            s.enc = timm.create_model(backbone, pretrained=False, features_only=True)
        chs = s.enc.feature_info.channels()
        s.n_scales = 3 if use_ms else 1
        chs = chs[-s.n_scales:]
        s.use_mask, s.use_asym = use_mask, use_asym
        s.lat = nn.ModuleList([nn.Sequential(nn.Conv2d(c, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.GELU()) for c in chs])
        s.asym = nn.ModuleList([Asym(dim) for _ in chs]) if use_asym else None
        s.gate = nn.Linear(2 * dim, 1)
        s.head = nn.Sequential(nn.LayerNorm(s.n_scales * 2 * dim), nn.Dropout(drop),
                               nn.Linear(s.n_scales * 2 * dim, 256), nn.GELU(), nn.Dropout(drop),
                               nn.Linear(256, n_cls))
        s.keep, s.last = False, None

    def forward(s, x, m):
        return s.head(s.encode(x, m))

    def encode(s, x, m):
        fs = s.enc(x)[-s.n_scales:]
        if not s.use_mask:
            m = torch.ones_like(m)
        vecs = []
        for i, (f, lat) in enumerate(zip(fs, s.lat)):
            z = lat(f)
            if s.use_asym:
                z = s.asym[i](z)
            if s.keep and i == len(fs) - 1:
                z.retain_grad(); s.last = z
            vecs.append(masked_pool(z, m))
        V = torch.stack(vecs, 1)
        w = torch.softmax(s.gate(V), 1)
        return (V * w).flatten(1)


def softmax_np(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def preprocess(path, size=224):
    g = load_gray(path)
    head, _ = brain_masks(g)
    ys, xs = np.where(head > 0)
    if len(ys) < 100:
        y0, y1, x0, x1 = 0, g.shape[0], 0, g.shape[1]
    else:
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    im, mk = g[y0:y1, x0:x1], head[y0:y1, x0:x1]
    h, w = im.shape
    s = max(h, w)
    pt, pl = (s - h) // 2, (s - w) // 2
    pad = ((pt, s - h - pt), (pl, s - w - pl))
    im = cv2.resize(np.pad(im, pad), (size, size), interpolation=cv2.INTER_AREA)
    mk = cv2.resize(np.pad(mk, pad), (size, size), interpolation=cv2.INTER_NEAREST)
    x = (im.astype(np.float32) / 255.0 - 0.449) / 0.226
    x = torch.from_numpy(np.stack([x] * 3))[None]
    m = torch.from_numpy((mk > 0).astype(np.float32))[None, None]
    return x, m


# class order and temperature saved by the training run
df = pd.read_csv(f"{OUT}/clean_splits.csv")
classes = df[["y", "label_name"]].drop_duplicates().sort_values("y").label_name.tolist()
with open(f"{OUT}/BSNet_effb0_results.json") as f:
    T = json.load(f)["T"]

model = BSNet("efficientnet_b0", len(classes), dim=64, drop=0.3, pretrained=False)
model.load_state_dict(torch.load(f"{OUT}/BSNet_effb0_best.pt", map_location="cpu"))
model.to(device).eval()

x, m = preprocess(IMAGE_PATH)
with torch.no_grad():
    h = model.encode(x.to(device), m.to(device))
    for layer in model.head.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()  # MC-Dropout on the classifier head only
    logits = np.stack([model.head(h).cpu().numpy()[0] for _ in range(MC_PASSES)])
    model.eval()

probs = softmax_np(logits / T).mean(0)
print("Prediction:", classes[probs.argmax()])
for name, p in zip(classes, probs):
    print(f"  {name}: {p:.4f}")
```

## 9. Contact

**Sabbir Hossain Durjoy**<br>
Health Informatics Research Lab (HIRL)<br>
Department of CSE<br>
Daffodil International University, Bangladesh<br>
Email: [hossain15-4724@diu.edu.bd](mailto:hossain15-4724@diu.edu.bd)

**Sabit Ahamed Preanto**<br>
Health Informatics Research Lab (HIRL)<br>
Department of CSE<br>
Daffodil International University, Bangladesh<br>
Email: [preanto15-5059@diu.edu.bd](mailto:preanto15-5059@diu.edu.bd)
