# CoNIC Challenge -- PyTorch Baseline

This repository provides a clean PyTorch baseline for the **Colon Nuclei Identification and Counting (CoNIC) Challenge**.

------------------------------------------------------------------------

## 📌 Overview

The CoNIC challenge has two subtasks:

1.  **Task 1 -- Nuclear Segmentation + Classification**
    -   Predict per-pixel segmentation masks for **7 classes**:
        background + 6 nuclei types.\
    -   Backbone: **U-Net** with skip connections, trained end-to-end in
        PyTorch.
2.  **Task 2 -- Nuclei Counts (Derived)**
    -   Counts are automatically **derived from Task 1** predictions
        using connected-component analysis.\
    -   Counting is restricted to the **central 224×224 crop** (as per
        challenge protocol).\
    -   Supports both **pixel-based** and **component-based** counting.

> The model is **not trained directly on counts**. Instead, counts are
> computed from segmentation logits and supervised via MSE loss.

------------------------------------------------------------------------

## 📂 Dataset Format

The official CoNIC dataset can be downloaded from the [CoNIC Challenge website](https://conic-challenge.grand-challenge.org/Home/)

Provided dataset (4,981 patches) must be placed under `./data/`:

-   `images.npy` → `[4981, 256, 256, 3]` (RGB uint8 patches)\
-   `labels.npy` → `[4981, 256, 256, 2]`
    -   channel 0 = instance IDs\
    -   channel 1 = class map `[0..6]`\
-   `counts.csv` → `[4981, 6]` nuclei counts for classes 1..6 (aligned
    row-wise)

Dataset license: **CC BY-NC-SA 4.0 (research only)**

------------------------------------------------------------------------

## 📁 Repo Layout

    conic-challenge-pytorch/
    ├── data/                  # images.npy, labels.npy, counts.csv
    ├── models/
    │   └── unet.py            # U-Net backbone
    ├── train.py               # training script
    ├── train_notebook.ipynb   # training script -> colab notebook code (outdated now. need updates, just copy it all from py to ipynb)
    ├── inference.py           # batch inference on .npy patches
    ├── inference.ipynb        # batch inference on .npy patches -> colab notebook code (outdated now. need updates, just copy it all from py to ipynb)
    ├── utils.py               # helper functions (counts, metrics, seed)
    ├── viz.py                 # Visualization utilities for CONIC Challenge
    ├── CoNIC/compute_stats.py # official evaluation script
    ├── requirements.txt
    ├── Dockerfile
    └── README.md

------------------------------------------------------------------------

## ⚙️ Setup

``` bash
git clone https://github.com/parthamehta123/conic-challenge-pytorch.git
cd conic-challenge-pytorch
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

------------------------------------------------------------------------

## 🚀 Training

Train a U-Net segmentation + count-loss baseline:

``` bash
python train.py   --data-dir data   --out-dir checkpoints   --epochs 50   --batch-size 4   --lr 1e-4   --class-weights 6 2 2 4 8 1 1   --dice-weight 0.7   --focal-gamma 1.5   --use-elastic   --oversample   --strong-aug
```

What it optimizes: - **Segmentation loss**: CrossEntropy (7 classes).\
- **Count loss**: MSE between GT counts and counts computed from
logits.\
- Weighted with **Dice** and **Focal loss** for better handling of class
imbalance.

Metrics each epoch: - `seg_loss`, `cnt_loss`, `pix_acc`, `mIoU` (train +
val)

Artifacts: - `checkpoints/last.pth` - `checkpoints/best.pth` (lowest
validation total loss)

------------------------------------------------------------------------

## 🔎 Inference

Run inference on patches (`[N,256,256,3]` uint8):

``` bash
python inference.py   --weights checkpoints/best.pth   --input-npy data/images.npy   --out-dir outputs   --batch-size 8   --use-connected-components   --auto-naming   --save-masks   --true-counts data/counts.csv
```

Outputs: - `counts.npy` → `[N,6]` predicted counts\
- `pred_counts.csv` → counts for regression evaluation\
- `pred_counts_calibrated.csv` → (if `--true-counts` provided,
calibrated regression)\
- `masks.npy` → `[N,256,256]` argmax segmentation masks\
- `pred_segclass.npy` → `[N,256,256,2]` instance + class maps

------------------------------------------------------------------------

## 📊 Evaluation

We rely on the **official CoNIC evaluation scripts** provided by the [TissueImageAnalytics/CoNIC](https://github.com/TissueImageAnalytics/CoNIC) repository.  
In particular, we use their `compute_stats.py` to calculate:

- **Segmentation & classification**: multi-class panoptic quality (mPQ+)
- **Cell composition regression**: multi-class coefficient of determination (R²)

Example (regression mode):

``` bash
python CoNIC/compute_stats.py   --mode="regression"   --pred outputs/run_xxx/pred_counts.csv   --true data/counts.csv
```

Typical flow: - **Raw counts**: baseline `multi_r2` ~ 0.15--0.25\
- **Calibrated counts**: `multi_r2` improves to ~0.45--0.50

------------------------------------------------------------------------

## 🐳 Docker

Build:

``` bash
docker build -t conic-pytorch .
```

Run (GPU):

``` bash
docker run --gpus all -v $PWD/data:/app/data -v $PWD/checkpoints:/app/checkpoints conic-pytorch   python train.py --data-dir data --out-dir checkpoints --epochs 5
```

Run (CPU):

``` bash
docker run -v $PWD/data:/app/data -v $PWD/checkpoints:/app/checkpoints conic-pytorch   python train.py --data-dir data --out-dir checkpoints --epochs 1 --cpu
```

------------------------------------------------------------------------

## ✅ Key Features

-   U-Net backbone with skip connections\
-   Joint **segmentation + count supervision**\
-   Augmentations: elastic, strong color/geometry, oversampling rare
    classes\
-   Inference: connected-component nuclei counting\
-   Supports MPS (Apple Silicon), CUDA, or CPU\
-   Outputs in **CoNIC-compatible formats** (`counts.csv`,
    `pred_segclass.npy`)

------------------------------------------------------------------------

## 📜 License

Dataset: **CC BY-NC-SA 4.0**\
Code: MIT License
