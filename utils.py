import random
import numpy as np
import torch


def set_seed(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_counts_from_seg(
    seg_logits: torch.Tensor,
    crop_start: int = 16,
    crop_end: int = 240,
    n_classes: int = 7,
) -> torch.Tensor:
    """
    Compute per-class counts (excluding background=0) from segmentation logits,
    restricted to the central 224x224 region.

    seg_logits: [B, n_classes, H, W]
    returns: [B, n_classes-1] (classes 1..6)
    """
    with torch.no_grad():
        preds = seg_logits.argmax(dim=1)  # [B,H,W]
        central = preds[:, crop_start:crop_end, crop_start:crop_end]
        out = []
        for b in range(central.size(0)):
            out.append([(central[b] == c).sum().item() for c in range(1, n_classes)])
        return torch.tensor(out, dtype=torch.float32, device=seg_logits.device)


def pixel_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    pred: [B,C,H,W] logits
    target: [B,H,W] long labels
    """
    with torch.no_grad():
        pred_cls = pred.argmax(dim=1)
        correct = (pred_cls == target).sum().item()
        total = target.numel()
        return correct / max(total, 1)


def mean_iou(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 7) -> float:
    """
    pred: [B,C,H,W] logits
    target: [B,H,W] long labels
    """
    with torch.no_grad():
        pred_cls = pred.argmax(dim=1)
        ious = []
        for c in range(num_classes):
            pred_c = pred_cls == c
            tgt_c = target == c
            inter = (pred_c & tgt_c).sum().item()
            union = (pred_c | tgt_c).sum().item()
            if union == 0:
                continue
            ious.append(inter / union)
        return float(np.mean(ious)) if ious else 0.0
