"""
Loss functions for lane segmentation.

Improvements over plain BCEWithLogitsLoss:
  - DiceLoss     → directly optimises the overlap metric
  - FocalLoss    → down-weights easy background pixels
  - CombinedLoss → weighted sum of BCE + Dice (+ optional Focal)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        flat_p = probs.view(-1)
        flat_t = targets.view(-1)
        intersection = (flat_p * flat_t).sum()
        return 1 - (2 * intersection + self.smooth) / (
            flat_p.sum() + flat_t.sum() + self.smooth
        )


class FocalLoss(nn.Module):
    """
    Focal loss for binary segmentation (Lin et al., 2017).
    Down-weights easy negatives so the model focuses on hard lane pixels.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probs  = torch.sigmoid(logits)
        pt     = torch.where(targets == 1, probs, 1 - probs)
        focal  = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class CombinedLoss(nn.Module):
    """
    Weighted combination of BCE + Dice (+ optional Focal).

    Args:
        bce_weight   : weight for BCEWithLogitsLoss
        dice_weight  : weight for DiceLoss
        focal_weight : weight for FocalLoss (0 to disable)
    """

    def __init__(
        self,
        bce_weight:   float = 0.5,
        dice_weight:  float = 0.4,
        focal_weight: float = 0.1,
        pos_weight:   float = 3.0,   # upweight lane pixels (rare class)
    ):
        super().__init__()
        self.bce_w   = bce_weight
        self.dice_w  = dice_weight
        self.focal_w = focal_weight

        # Register pos_weight as a buffer so it automatically moves to the
        # correct device (GPU/CPU) when criterion.to(device) is called.
        # Using a plain torch.tensor() leaves it on CPU permanently and
        # causes "Expected all tensors on same device" at runtime on GPU.
        self.register_buffer("pos_weight", torch.tensor([pos_weight]))
        self.dice  = DiceLoss()
        self.focal = FocalLoss() if focal_weight > 0 else None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Use F.binary_cross_entropy_with_logits directly so pos_weight
        # (now a registered buffer on the correct device) is passed fresh
        # each call — avoids any stale CPU reference from nn.BCEWithLogitsLoss.
        bce  = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight
        )
        loss = self.bce_w * bce
        loss = loss + self.dice_w * self.dice(logits, targets)
        if self.focal is not None and self.focal_w > 0:
            loss = loss + self.focal_w * self.focal(logits, targets)
        return loss


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────

def dice_score(pred_mask: torch.Tensor, true_mask: torch.Tensor,
               threshold: float = 0.5, smooth: float = 1.0) -> float:
    """Compute Dice coefficient (F1) for a batch."""
    pred = (torch.sigmoid(pred_mask) > threshold).float()
    flat_p = pred.view(-1)
    flat_t = true_mask.view(-1)
    intersection = (flat_p * flat_t).sum().item()
    return (2 * intersection + smooth) / (flat_p.sum().item() + flat_t.sum().item() + smooth)


def iou_score(pred_mask: torch.Tensor, true_mask: torch.Tensor,
              threshold: float = 0.5, smooth: float = 1.0) -> float:
    """Compute Intersection-over-Union for a batch."""
    pred = (torch.sigmoid(pred_mask) > threshold).float()
    flat_p = pred.view(-1)
    flat_t = true_mask.view(-1)
    inter  = (flat_p * flat_t).sum().item()
    union  = flat_p.sum().item() + flat_t.sum().item() - inter
    return (inter + smooth) / (union + smooth)


if __name__ == "__main__":
    logits  = torch.randn(2, 1, 256, 512)
    targets = (torch.rand(2, 1, 256, 512) > 0.85).float()
    criterion = CombinedLoss()
    loss = criterion(logits, targets)
    print(f"Loss: {loss.item():.4f}")
    print(f"Dice: {dice_score(logits, targets):.4f}")
    print(f"IoU:  {iou_score(logits, targets):.4f}")
