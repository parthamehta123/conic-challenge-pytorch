# eval_counts.py
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, confusion_matrix

CLASS_NAMES = [
    "Epithelial",
    "Lymphocyte",
    "Plasma",
    "Eosinophil",
    "Neutrophil",
    "Connective",
]


def evaluate_counts(preds, gt, out_dir):
    # Metrics
    mae = mean_absolute_error(gt, preds, multioutput="raw_values")
    mse = mean_squared_error(gt, preds, multioutput="raw_values")
    rmse = np.sqrt(mse)

    overall_mae = mae.mean()
    overall_rmse = rmse.mean()

    print("\n=== Task 2: Counts Evaluation ===")
    print(f"Overall MAE:  {overall_mae:.3f}")
    print(f"Overall RMSE: {overall_rmse:.3f}")
    print("\nClass-wise MAE / RMSE:")
    for i, cname in enumerate(CLASS_NAMES):
        print(f"  {cname:12s}  MAE={mae[i]:.3f}   RMSE={rmse[i]:.3f}")

    # --- Bar plot of MAE & RMSE ---
    x = np.arange(len(CLASS_NAMES))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, mae, width, label="MAE")
    ax.bar(x + width / 2, rmse, width, label="RMSE")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel("Error")
    ax.set_title("Class-wise Errors (Task 2)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/counts_errors_bar.png")
    plt.close()


def evaluate_masks(pred_masks, gt_masks, out_dir):
    print("\n=== Task 1: Segmentation Evaluation ===")

    # Flatten all pixels across all images
    y_true = gt_masks.flatten()
    y_pred = pred_masks.flatten()

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(7))  # 0=background
    cm_norm = cm.astype(np.float32) / cm.sum(axis=1, keepdims=True)

    # Plot raw counts
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm[1:, 1:],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Ground Truth")
    plt.title("Task 1 – Confusion Matrix (Counts)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_counts.png")
    plt.close()

    # Plot normalized
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_norm[1:, 1:],
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Ground Truth")
    plt.title("Task 1 – Confusion Matrix (Normalized)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_normalized.png")
    plt.close()

    # --- IoU & Dice per class ---
    iou_scores = []
    dice_scores = []
    for cls in range(1, 7):  # skip background
        pred_mask_cls = pred_masks == cls
        gt_mask_cls = gt_masks == cls

        inter = np.logical_and(pred_mask_cls, gt_mask_cls).sum()
        union = np.logical_or(pred_mask_cls, gt_mask_cls).sum()
        iou = inter / union if union > 0 else np.nan

        dice = (
            (2 * inter) / (pred_mask_cls.sum() + gt_mask_cls.sum())
            if (pred_mask_cls.sum() + gt_mask_cls.sum()) > 0
            else np.nan
        )

        iou_scores.append(iou)
        dice_scores.append(dice)

    print("\nClass-wise IoU / Dice:")
    for cname, iou, dice in zip(CLASS_NAMES, iou_scores, dice_scores):
        print(f"  {cname:12s}  IoU={iou:.3f}   Dice={dice:.3f}")

    print(f"\nMean IoU:  {np.nanmean(iou_scores):.3f}")
    print(f"Mean Dice: {np.nanmean(dice_scores):.3f}")

    # Bar plot for IoU & Dice
    x = np.arange(len(CLASS_NAMES))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, iou_scores, width, label="IoU")
    ax.bar(x + width / 2, dice_scores, width, label="Dice")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("Class-wise IoU & Dice (Task 1)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/iou_dice_bar.png")
    plt.close()

    print(f"✓ IoU & Dice plots saved to {out_dir}/")


def main(args):
    out_dir = args.out_dir or "eval_outputs"
    os.makedirs(out_dir, exist_ok=True)

    # --- Task 2 (counts) ---
    preds = np.load(args.pred_counts)
    gt = pd.read_csv(args.gt_csv).values
    assert (
        preds.shape == gt.shape
    ), "Predictions and ground truth counts must match shape"
    evaluate_counts(preds, gt, out_dir)

    # --- Task 1 (segmentation masks) ---
    if args.pred_masks and args.gt_masks:
        pred_masks = np.load(args.pred_masks)
        gt_all = np.load(args.gt_masks)

        # GT: use classification channel only (channel=1)
        if gt_all.ndim == 4 and gt_all.shape[-1] == 2:
            gt_masks = gt_all[..., 1]
        else:
            gt_masks = gt_all

        assert (
            pred_masks.shape == gt_masks.shape
        ), f"Shape mismatch: preds {pred_masks.shape}, gt {gt_masks.shape}"
        evaluate_masks(pred_masks, gt_masks, out_dir)


if __name__ == "__main__":
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pred-counts", type=str, required=True, help="Path to predicted counts.npy"
    )
    ap.add_argument(
        "--gt-csv", type=str, required=True, help="Path to ground truth counts.csv"
    )
    ap.add_argument("--pred-masks", type=str, help="Optional: predicted masks.npy")
    ap.add_argument("--gt-masks", type=str, help="Optional: ground truth masks.npy")
    ap.add_argument("--out-dir", type=str, default=None, help="Where to save plots")
    args = ap.parse_args()
    main(args)
