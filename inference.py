import argparse
import os
import numpy as np
import torch
from scipy.ndimage import label
import datetime
import pandas as pd
from models.unet import UNet
from utils import compute_counts_from_seg
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

CROP_START = 16
CROP_END = 240


def _ensure_mask_shape(mask, target_shape=(256, 256)):
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.shape != target_shape:
        fixed = np.zeros(target_shape, dtype=np.uint8)
        h = min(mask.shape[0], target_shape[0])
        w = min(mask.shape[1], target_shape[1])
        fixed[:h, :w] = mask[:h, :w]
        mask = fixed
    return mask


def load_model(weights: str, device: torch.device):
    model = UNet(n_classes=7).to(device)
    state = torch.load(weights, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_images_from_npy(path: str, device: torch.device):
    """
    Expects npy of shape [N,256,256,3] uint8.
    Returns float tensor [N,3,256,256] in [0,1].
    """
    arr = np.load(path)
    assert arr.ndim == 4 and arr.shape[1:] == (
        256,
        256,
        3,
    ), "Expected [N,256,256,3] array."
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return t.to(device)


def counts_from_components(mask: np.ndarray) -> np.ndarray:
    """
    mask: [256,256] uint8 predicted class labels (0=bg, 1..6=nuclei classes)
    Returns [6] counts by connected components intersecting central 224x224 crop.
    """
    counts = np.zeros(6, dtype=np.int32)

    # connected components over entire mask
    struct = np.ones((3, 3), dtype=np.int32)
    labeled, num = label(mask > 0, structure=struct)

    for comp_id in range(1, num + 1):
        comp_mask = labeled == comp_id
        if not comp_mask[CROP_START:CROP_END, CROP_START:CROP_END].any():
            continue  # skip components outside central crop

        # majority class inside this component
        cls_vals = mask[comp_mask]
        cls_vals = cls_vals[cls_vals > 0]
        if cls_vals.size == 0:
            continue
        cls = int(np.bincount(cls_vals).argmax())  # 1..6
        counts[cls - 1] += 1

    return counts


def main(args):
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
        print("Using device: cuda")
    elif torch.backends.mps.is_available() and not args.cpu:
        device = torch.device("mps")
        print("Using device: mps")
    else:
        device = torch.device("cpu")
        print("Using device: cpu")

    model = load_model(args.weights, device)
    imgs = load_images_from_npy(args.input_npy, device)
    all_counts = []
    all_masks = [] if args.save_masks else None
    all_segclass = []   # NEW

    with torch.no_grad():
        bs = args.batch_size
        for i in range(0, imgs.size(0), bs):
            batch = imgs[i : i + bs]
            seg_logits = model(batch)  # [B,7,256,256]

            preds = seg_logits.argmax(dim=1).cpu().numpy().astype(np.uint8)

            for j in range(preds.shape[0]):
                # Counts
                if args.use_connected_components:
                    cnts = counts_from_components(preds[j])
                else:
                    cnts = (
                        compute_counts_from_seg(seg_logits[j : j + 1]).cpu().numpy()[0]
                    )
                all_counts.append(cnts)

                # Segmentation + classification map (CoNIC format)
                struct = np.ones((3, 3), dtype=np.int32)
                inst_map, _ = label(preds[j] > 0, structure=struct)
                class_map = preds[j]
                segclass = np.stack([inst_map, class_map], axis=-1)
                all_segclass.append(segclass)

                # Raw masks (optional)
                if args.save_masks:
                    all_masks.append(_ensure_mask_shape(preds[j]))

    all_counts = np.stack(all_counts, axis=0).astype(np.int32)
    all_segclass = np.stack(all_segclass, axis=0)

    # Make unique output folder with timestamp if not explicitly disabled
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir
    if args.auto_naming:
        out_dir = os.path.join(args.out_dir, f"run_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)

    # Save counts.npy
    np.save(os.path.join(out_dir, "counts.npy"), all_counts)
    print(f"✓ Saved counts.npy to {out_dir} (shape {all_counts.shape})")

        # Save pred_counts.csv for regression eval
    df = pd.DataFrame(all_counts, columns=[
        "neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective"
    ])
    df.to_csv(os.path.join(out_dir, "pred_counts.csv"), index=False)
    print(f"✓ Saved pred_counts.csv to {out_dir}")

    # --- Calibration step (if ground truth provided) ---
    if args.true_counts is not None and os.path.exists(args.true_counts):
        print("Fitting linear regression calibration...")
        true = pd.read_csv(args.true_counts).values
        pred = df.values

        lr = LinearRegression().fit(pred, true)
        pred_cal = lr.predict(pred)

        # Save calibrated predictions
        df_cal = pd.DataFrame(pred_cal, columns=df.columns)
        df_cal.to_csv(os.path.join(out_dir, "pred_counts_calibrated.csv"), index=False)
        print(f"✓ Saved calibrated pred_counts_calibrated.csv to {out_dir}")

        # Report R2 before/after
        print("Raw multi_r2:", r2_score(true, pred, multioutput="uniform_average"))
        print("Calibrated multi_r2:", r2_score(true, pred_cal, multioutput="uniform_average"))
    else:
        print("No ground truth counts provided → skipping calibration.")

    # Save masks.npy (optional)
    if args.save_masks:
        all_masks = np.stack(all_masks, axis=0)
        np.save(os.path.join(out_dir, "masks.npy"), all_masks)
        print(f"✓ Saved masks.npy to {out_dir} (shape {all_masks.shape})")

    # Save pred_segclass.npy for segmentation eval
    np.save(os.path.join(out_dir, "pred_segclass.npy"), all_segclass)
    print(f"✓ Saved pred_segclass.npy to {out_dir} (shape {all_segclass.shape})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Run inference on CoNIC patches. Always saves counts.npy, "
                    "pred_counts.csv (for regression), and pred_segclass.npy (for seg+class). "
                    "Optionally saves raw masks.npy."
    )
    ap.add_argument("--weights", type=str, default="checkpoints/best.pth",
                    help="Path to trained model weights (.pth)")
    ap.add_argument("--input-npy", type=str, required=True,
                    help="Path to [N,256,256,3] uint8 npy patches")
    ap.add_argument("--out-dir", type=str, default="outputs",
                    help="Directory to save inference results")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="Batch size for inference")
    ap.add_argument("--cpu", action="store_true",
                    help="Force CPU even if CUDA/MPS is available")
    ap.add_argument("--save-masks", action="store_true",
                    help="Also save raw argmax segmentation masks to masks.npy")
    ap.add_argument("--use-connected-components", action="store_true",
                    help="Count nuclei via connected components (default). "
                         "If disabled, falls back to pixel-counting.")
    ap.add_argument("--auto-naming", action="store_true",
                    help="Save outputs in a timestamped subfolder under out-dir")
    ap.add_argument("--true-counts", type=str, default=None,
                    help="Optional path to ground truth counts.csv for calibration")
    args = ap.parse_args()
    main(args)
