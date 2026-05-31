# Active Contour Tumor Segmentation

> **University project** — Image Processing

A desktop application for semi-automatic tumor segmentation in medical images using **active contour models** (snakes). Supports CT and ultrasound (US) images with three distinct algorithms and a PyQt6 GUI with live parameter tuning and quantitative evaluation metrics.

---

## Screenshots

| CT — example 1 | CT — example 2 | Ultrasound |
|:-:|:-:|:-:|
| ![CT scan 1](imgs/img1.png) | ![CT scan 2](imgs/img2.png) | ![Ultrasound](imgs/img3.png) |

---

## Algorithms

| Algorithm | Reference | Notes |
|---|---|---|
| **Kass classic snake** | Kass et al., 1988 | Gradient-based external force, iterative matrix solve |
| **Balloon snake** | Cohen, 1991 | Adds inflation force to prevent contour collapse |
| **BFGS snake** | — | Energy minimization via quasi-Newton optimizer |

All three algorithms optionally use **Gradient Vector Flow (GVF)** as the external force field, which extends the capture range and handles concavities better than raw image gradients.

---

## How it works

1. Load a grayscale medical image (CT or US — detected automatically from the filename)
2. **Click once** on the image to set the center of the initial circle contour
3. **Click again** to set the radius
4. Choose an algorithm, tune parameters with the sliders, and hit **Run**
5. The final contour appears in the right panel; if a ground-truth annotation exists in the dataset, Dice, IoU and Hausdorff distance are computed automatically

---

## Project structure

```
src/
├── gui.py              # PyQt6 application — main entry point
├── main.py             # Legacy CLI entry point
├── preprocessing.py    # Median blur / CLAHE + Gaussian smoothing
├── edge_map.py         # Sobel gradient edge map
├── gvf.py              # Gradient Vector Flow computation
├── init_contour.py     # Circle contour initialisation
├── io_utils.py         # Image loading, dataset pair discovery
├── viz.py              # Matplotlib static visualisation (CLI)
└── snakes/
    ├── kass_classic.py
    ├── balloon.py
    └── bfgs_snake.py
imgs/                   # Screenshots used in this README
```

---

## Requirements

Python 3.10 or newer.

```
PyQt6>=6.5
matplotlib>=3.7
numpy>=1.24
scipy>=1.10
opencv-python>=4.8
```

Install everything at once:

```bash
pip install -r requirements.txt
```

`requirements.txt` contents:

```
PyQt6>=6.5
matplotlib>=3.7
numpy>=1.24
scipy>=1.10
opencv-python>=4.8
```

---

## Running the GUI

```bash
cd src
python gui.py
```

### Legacy CLI (no GUI)

```bash
cd src
python main.py
```

The CLI will prompt you to choose an algorithm, initialisation mode, and image path via a file dialog.

---

## Dataset conventions

The code expects a folder structure where unmarked images live next to or near their ground-truth counterparts, identified by the keywords `nemarcat` / `marcat` in filenames or folder names:

```
Imagini/
├── set1_nemarcat/
│   ├── case01.png
│   └── case02.png
└── set1_marcat/
    ├── case01.png   ← ground truth for case01
    └── case02.png
```

If no annotated pair is found, the app still works — metrics are simply not shown.

---

## Evaluation metrics

When a ground-truth annotation is available, three metrics are computed after each run:

- **Dice score** — overlap coefficient; > 0.7 is considered good (shown in green)
- **IoU** (Jaccard index) — intersection over union; > 0.5 good
- **Hausdorff distance** — maximum boundary deviation in pixels

---

## Notes

- Medical images from the dataset are not included in this repository. The [BUSI dataset](https://scholar.cu.edu.eg/?q=afahmy/pages/BUSI_Dataset) (breast ultrasound) is a publicly available alternative.
- Modality (CT vs US) is inferred from the file path; images containing `ct` or `computed` in their path are treated as CT, everything else as ultrasound.
- GVF computation is the most expensive step; disable it with the checkbox in the GUI if you need faster iterations during parameter tuning.
