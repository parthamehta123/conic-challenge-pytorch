import argparse
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

import matplotlib.pyplot as plt
import cv2

from models.unet import UNet
from utils import set_seed, compute_counts_from_seg, pixel_accuracy, mean_iou
import albumentations as A
from torch.utils.data import WeightedRandomSampler

CLASS_NAMES = [
    "Epithelial",
    "Lymphocyte",
    "Plasma",
    "Eosinophil",
    "Neutrophil",
    "Connective",
]

# ---------------- Dataset ----------------
class CoNICDataset(Dataset):
    def __init__(self, data_dir: str, crop_size: int = 224,
             use_elastic: bool = False, strong_aug: bool = False):
        self.images = np.load(os.path.join(data_dir, "images.npy"))
        self.labels = np.load(os.path.join(data_dir, "labels.npy"))
        self.counts = pd.read_csv(os.path.join(data_dir, "counts.csv")).values
        assert self.images.shape[0] == self.labels.shape[0] == self.counts.shape[0]

        self.crop_size = crop_size
        self.crop_start = (256 - crop_size) // 2
        self.crop_end = self.crop_start + crop_size

        # --- Albumentations Augmentations ---
        base_transforms = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
        ]

        if strong_aug:
            base_transforms += [
                A.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1,
                    p=0.3,
                ),
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.3,
                    border_mode=cv2.BORDER_REFLECT,
                ),
            ]

        if use_elastic:
            base_transforms.append(
                A.ElasticTransform(alpha=20, sigma=4, alpha_affine=0, p=0.3)
            )

        self.augment_fn = A.Compose(base_transforms)


    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.uint8)
        class_map = self.labels[idx, :, :, 1].astype(np.int64)
        counts = self.counts[idx].astype(np.float32)

        # Apply Albumentations (both image + mask)
        augmented = self.augment_fn(image=img, mask=class_map)
        img = augmented["image"]
        class_map = augmented["mask"]

        # Convert to tensors
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        class_map = torch.from_numpy(class_map).long()
        counts = torch.from_numpy(counts)

        central = class_map[self.crop_start:self.crop_end, self.crop_start:self.crop_end]
        return img, class_map, central, counts


# ---------------- Metrics ----------------
def compute_iou_dice(y_pred, y_true, n_classes=7):
    iou_scores, dice_scores = [], []
    for cls in range(1, n_classes):
        pred_mask, true_mask = (y_pred == cls), (y_true == cls)
        inter = np.logical_and(pred_mask, true_mask).sum()
        union = np.logical_or(pred_mask, true_mask).sum()
        iou = inter / union if union > 0 else np.nan
        dice = (
            (2 * inter) / (pred_mask.sum() + true_mask.sum())
            if (pred_mask.sum() + true_mask.sum()) > 0
            else np.nan
        )
        iou_scores.append(iou)
        dice_scores.append(dice)
    return np.array(iou_scores), np.array(dice_scores)


def make_overlay(image, gt_mask, pred_mask):
    img = (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
    gt_edges = cv2.Canny(gt_mask.astype(np.uint8) * 40, 50, 150)
    pred_edges = cv2.Canny(pred_mask.astype(np.uint8) * 40, 50, 150)
    overlay = img.copy()
    overlay[gt_edges > 0] = [0, 255, 0]
    overlay[pred_edges > 0] = [255, 0, 0]
    return overlay.transpose(2, 0, 1) / 255.0

# ---------------- Adding Focal Loss with per-class alpha ----------------
# ---------------- Loss functions ----------------
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, weight=self.alpha, reduction="none"
        )
        pt = torch.exp(-ce_loss)  # prob of correct class
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


# ---------------- Adding Dice Loss ----------------
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        # inputs: [B,C,H,W]
        # targets: [B,H,W]
        inputs = torch.softmax(inputs, dim=1)
        targets_onehot = torch.nn.functional.one_hot(
            targets, num_classes=inputs.size(1)
        ).permute(0, 3, 1, 2).float()

        inter = (inputs * targets_onehot).sum(dim=(2, 3))
        union = inputs.sum(dim=(2, 3)) + targets_onehot.sum(dim=(2, 3))
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


# ---------------- Add early stopping ----------------
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

# ---------------- Training ----------------
def train(args):
    set_seed(args.seed)
    ds_full = CoNICDataset(args.data_dir, crop_size=args.crop_size, use_elastic=args.use_elastic, strong_aug=args.strong_aug)
    n_val = max(1, int(0.1 * len(ds_full)))
    train_ds, val_ds = torch.utils.data.random_split(
        ds_full, [len(ds_full) - n_val, n_val], generator=torch.Generator().manual_seed(args.seed)
    )

    # Wrap train_ds with augmentation
    train_ds.dataset.augment = True

    # ---------------- Oversampling Sampler ----------------
    if args.oversample:
        # Use the counts.csv values to weight patches
        counts_all = ds_full.counts  # shape [N, num_classes]
        class_freq = counts_all.sum(axis=0) + 1e-6
        inv_freq = 1.0 / class_freq

        sample_weights = []
        for i in train_ds.indices:
            patch_counts = counts_all[i]
            score = (inv_freq * patch_counts).sum()
            sample_weights.append(score)

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=True,
        )
    else:
        # Default: shuffle
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    print(f"Using device: {device}")

    model = UNet(n_classes=7, small=args.small_unet).to(device)

    # If --balanced is set, override class weights to inverse-frequency
    if args.balanced:
        args.class_weights = [12.0, 3.0, 3.0, 8.0, 15.0, 2.0, 2.0]
        
    # class weights from dataset distribution (manual balance)
    class_weights = torch.tensor(args.class_weights, device=device)
    seg_criterion = FocalLoss(alpha=class_weights, gamma=args.focal_gamma)
    count_criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )

    crop_start, crop_end = (256 - args.crop_size) // 2, (
        256 - args.crop_size
    ) // 2 + args.crop_size
    best_val = float("inf")
    writer = SummaryWriter(log_dir="runs/conic_experiment")

    early_stopper = EarlyStopping(patience=20, min_delta=5e-5)

    # before training loop
    dice_loss_fn = DiceLoss()

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        seg_loss_sum = cnt_loss_sum = pa_sum = miou_sum = steps = 0
        for images, class_map, _, counts in tqdm(
            train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]"
        ):
            images, class_map, counts = (
                images.to(device),
                class_map.to(device),
                counts.to(device),
            )
            optimizer.zero_grad()
            seg_out = model(images)
            # Mixed loss: focal + dice
            focal_val = seg_criterion(seg_out, class_map)
            dice_val = dice_loss_fn(seg_out, class_map)
            loss_seg = focal_val + args.dice_weight * dice_val
            loss_cnt = count_criterion(
                compute_counts_from_seg(seg_out, crop_start, crop_end, n_classes=7),
                counts,
            )
            (loss_seg + loss_cnt).backward()
            optimizer.step()
            # Logging (per batch)
            writer.add_scalar("Train/Loss_Focal", focal_val.item(), epoch * len(train_loader) + steps)
            writer.add_scalar("Train/Loss_Dice", dice_val.item(), epoch * len(train_loader) + steps)
            writer.add_scalar("Train/Loss_SegTotal", loss_seg.item(), epoch * len(train_loader) + steps)
            writer.add_scalar("Train/Loss_Cnt", loss_cnt.item(), epoch * len(train_loader) + steps)
            seg_loss_sum += loss_seg.item()
            cnt_loss_sum += loss_cnt.item()
            pa_sum += pixel_accuracy(seg_out, class_map)
            miou_sum += mean_iou(seg_out, class_map, num_classes=7)
            steps += 1
        train_log = {
            "seg_loss": seg_loss_sum / steps,
            "cnt_loss": cnt_loss_sum / steps,
            "pix_acc": pa_sum / steps,
            "mIoU": miou_sum / steps,
        }

        # ---- Oversampling Check (only for training loader) ----
        if args.oversample:
            epoch_class_counts = np.zeros(len(CLASS_NAMES), dtype=int)
            for _, _, _, counts in train_loader:
                batch_counts = counts.sum(dim=0).cpu().numpy().astype(int)
                epoch_class_counts += batch_counts

            print("\n[Oversample Stats] Approx total nuclei per class this epoch:")
            for i, (cname, ccount) in enumerate(zip(CLASS_NAMES, epoch_class_counts)):
                print(f"  {cname:12s}: {ccount}")
                writer.add_scalar(f"Oversample/{cname}", ccount, epoch)

            # Also log mean count across classes for quick comparison
            mean_count = epoch_class_counts.mean()
            writer.add_scalar("Oversample/MeanCount", mean_count, epoch)

        # Validate
        model.eval()
        seg_v = cnt_v = pa_v = miou_v = vsteps = 0
        val_iou_scores, val_dice_scores = [], []
        with torch.no_grad():
            for images, class_map, _, counts in tqdm(
                val_loader, desc=f"Epoch {epoch}/{args.epochs} [valid]"
            ):
                images, class_map, counts = (
                    images.to(device),
                    class_map.to(device),
                    counts.to(device),
                )
                seg_out = model(images)
                # Mixed loss: focal + dice
                focal_val = seg_criterion(seg_out, class_map)
                dice_val = dice_loss_fn(seg_out, class_map)
                v_seg = focal_val + args.dice_weight * dice_val
                v_cnt = count_criterion(
                    compute_counts_from_seg(seg_out, crop_start, crop_end, n_classes=7),
                    counts,
                )
                # Logging (per batch)
                writer.add_scalar("Val/Loss_Focal", focal_val.item(), epoch * len(val_loader) + vsteps)
                writer.add_scalar("Val/Loss_Dice", dice_val.item(), epoch * len(val_loader) + vsteps)
                writer.add_scalar("Val/Loss_SegTotal", v_seg.item(), epoch * len(val_loader) + vsteps)
                writer.add_scalar("Val/Loss_Cnt", v_cnt.item(), epoch * len(val_loader) + vsteps)
                seg_v += v_seg.item()
                cnt_v += v_cnt.item()
                pa_v += pixel_accuracy(seg_out, class_map)
                miou_v += mean_iou(seg_out, class_map, num_classes=7)
                vsteps += 1
                preds, gts = (
                    seg_out.argmax(dim=1).cpu().numpy(),
                    class_map.cpu().numpy(),
                )
                for p, g in zip(preds, gts):
                    iou, dice = compute_iou_dice(p, g, n_classes=7)
                    val_iou_scores.append(iou)
                    val_dice_scores.append(dice)
            val_log = {
                "seg_loss": seg_v / vsteps,
                "cnt_loss": cnt_v / vsteps,
                "pix_acc": pa_v / vsteps,
                "mIoU": miou_v / vsteps,
            }
            val_iou_scores, val_dice_scores = np.nanmean(
                np.vstack(val_iou_scores), axis=0
            ), np.nanmean(np.vstack(val_dice_scores), axis=0)

        # Print per-class metrics
        print("\nValidation IoU/Dice per class:")
        for cname, iou, dice in zip(CLASS_NAMES, val_iou_scores, val_dice_scores):
            print(f"  {cname:12s} IoU={iou:.3f}  Dice={dice:.3f}")
        print(
            f"Mean IoU: {np.nanmean(val_iou_scores):.3f}, Mean Dice: {np.nanmean(val_dice_scores):.3f}"
        )
        print(f"\nEpoch {epoch} Train: {train_log}  Val: {val_log}")

        # Log to TensorBoard
        for k, v in train_log.items():
            writer.add_scalar(f"Train/{k}", v, epoch)
        for k, v in val_log.items():
            writer.add_scalar(f"Val/{k}", v, epoch)
        for i, cname in enumerate(CLASS_NAMES):
            writer.add_scalar(f"IoU/{cname}", val_iou_scores[i], epoch)
            writer.add_scalar(f"Dice/{cname}", val_dice_scores[i], epoch)
        writer.add_scalar("IoU/Mean", np.nanmean(val_iou_scores), epoch)
        writer.add_scalar("Dice/Mean", np.nanmean(val_dice_scores), epoch)

        # Save checkpoints
        os.makedirs(args.out_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(args.out_dir, "last.pth"))
        composite = val_log["seg_loss"] + val_log["cnt_loss"]
        scheduler.step(composite)
        # log and print current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}: LR = {current_lr}")
        writer.add_scalar("LR", current_lr, epoch)
        if composite < best_val:
            best_val = composite
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pth"))
            print(f"✓ Saved best model to {os.path.join(args.out_dir, 'best.pth')}")

        early_stopper(composite)
        if early_stopper.early_stop:
          print("Early stopping triggered.")
          break

    writer.close()
    print("Done!")


# ---------------- CLI ----------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, default="checkpoints")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--cpu", action="store_true")
    p.add_argument(
        "--crop-size",
        type=int,
        default=224,
        help="Set 224 for full, 128 for faster CPU training",
    )
    p.add_argument(
        "--small-unet",
        action="store_true",
        help="Use smaller UNet for faster CPU training",
    )
    p.add_argument(
        "--dice-weight",
        type=float,
        default=0.5,
        help="Weight for Dice loss in combined segmentation loss"
    )
    p.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focusing parameter gamma for Focal Loss"
    )
    p.add_argument(
        "--class-weights",
        type=float,
        nargs="+",
        default=[12.0, 3.0, 3.0, 8.0, 15.0, 2.0, 2.0],
        help="Per-class weights for Focal Loss (list of floats, length = num_classes)"
    )
    p.add_argument(
        "--balanced",
        action="store_true",
        help="Use preset class weights [12, 3, 3, 8, 15, 2, 2] for Focal Loss"
    )
    p.add_argument(
        "--use-elastic",
        action="store_true",
        help="Enable elastic transform augmentation"
    )
    p.add_argument(
        "--oversample",
        action="store_true",
        help="Use WeightedRandomSampler to oversample rare classes"
    )
    p.add_argument(
        "--strong-aug",
        action="store_true",
        help="Enable stronger augmentation (color jitter, shift/scale/rotate)"
    )


    args = p.parse_args()
    train(args)
