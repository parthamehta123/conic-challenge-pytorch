# Visualization utilities for CONIC Challenge
# - Plot training curves from TensorBoard logs
# - Show random qualitative examples of predictions
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import random
from tensorboard.backend.event_processing import event_accumulator

# -----------------------------
# 1. TensorBoard curve loader
# -----------------------------
def plot_training_curves(logdir, out_path=None):
    ea = event_accumulator.EventAccumulator(logdir)
    ea.Reload()

    metrics = ["Train/seg_loss", "Val/seg_loss",
               "Train/cnt_loss", "Val/cnt_loss",
               "Train/mIoU", "Val/mIoU"]

    plt.figure(figsize=(12, 8))
    for m in metrics:
        if m in ea.Tags()["scalars"]:
            events = ea.Scalars(m)
            steps = [e.step for e in events]
            vals = [e.value for e in events]
            plt.plot(steps, vals, label=m)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Training curves")
    plt.legend()
    if out_path:
        plt.savefig(out_path, dpi=200)
    plt.show()


# -----------------------------
# 2. Random qualitative patches
# -----------------------------
def plot_examples(data_dir, pred_dir, n=4):
    images = np.load(os.path.join(data_dir, "images.npy"))
    labels = np.load(os.path.join(data_dir, "labels.npy"))[:, :, :, 1]
    preds = np.load(os.path.join(pred_dir, "masks.npy"))

    idxs = random.sample(range(len(images)), n)
    plt.figure(figsize=(12, 3 * n))
    for i, idx in enumerate(idxs):
        plt.subplot(n, 3, i * 3 + 1)
        plt.imshow(images[idx])
        plt.title(f"Input {idx}")
        plt.axis("off")

        plt.subplot(n, 3, i * 3 + 2)
        plt.imshow(labels[idx], cmap="tab20")
        plt.title("Ground Truth")
        plt.axis("off")

        plt.subplot(n, 3, i * 3 + 3)
        plt.imshow(preds[idx], cmap="tab20")
        plt.title("Prediction")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


# -----------------------------
# Main CLI
# -----------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data",
                    help="Path with images.npy and labels.npy")
    ap.add_argument("--pred-dir", type=str, required=True,
                    help="Path with outputs/masks.npy")
    ap.add_argument("--logdir", type=str, default="runs/conic_experiment",
                    help="TensorBoard logdir to plot curves from")
    args = ap.parse_args()

    if os.path.exists(args.logdir):
        print(f"Plotting training curves from {args.logdir}")
        plot_training_curves(args.logdir, out_path="training_curves.png")
    else:
        print("⚠️ No TensorBoard logdir found, skipping curves")

    print(f"Showing qualitative examples from {args.pred_dir}")
    plot_examples(args.data_dir, args.pred_dir, n=5)
