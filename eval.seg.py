import argparse
import sys
import torch
from torch.utils.data import DataLoader, Subset

from dataset.dataset import TuSimpleDataset
from models.unet.unet import AttentionUNet


def compute_metrics(pred, target, threshold=0.5, eps=1e-7):
    pred   = (torch.sigmoid(pred) > threshold).float()
    target = target.float()

    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()

    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    dice      = (2 * tp) / (2 * tp + fp + fn + eps)
    iou       = tp / (tp + fp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)

    return dice.item(), iou.item(), precision.item(), recall.item(), f1.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",      default="dataset/TUSimple/train_set")
    parser.add_argument("--weights",   default="lane_model.pth")
    parser.add_argument("--img-h",     type=int,   default=256)
    parser.add_argument("--img-w",     type=int,   default=512)
    parser.add_argument("--batch",     type=int,   default=4)
    parser.add_argument("--workers",   type=int,   default=None)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Default workers: 0 on Windows to avoid multiprocessing issues
    if args.workers is None:
        workers = 0 if sys.platform.startswith("win") else 4
    else:
        workers = args.workers

    val_base = TuSimpleDataset(
        root=args.data,
        split="val",
        height=args.img_h,
        width=args.img_w,
    )

    n_total = len(val_base)
    n_val   = max(1, int(n_total * args.val_split))

    indices = torch.randperm(
        n_total,
        generator=torch.Generator().manual_seed(42)
    ).tolist()

    val_idx = indices[:n_val]
    val_ds  = Subset(val_base, val_idx)

    loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    model = AttentionUNet().to(device)

    ckpt = torch.load(args.weights, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)

    model.eval()

    total_dice = total_iou = total_precision = total_recall = total_f1 = 0.0
    n_batches  = 0

    with torch.no_grad():
        for imgs, masks in loader:
            imgs  = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            preds = model(imgs)

            dice, iou, precision, recall, f1 = compute_metrics(
                preds, masks, threshold=args.threshold
            )

            total_dice      += dice
            total_iou       += iou
            total_precision += precision
            total_recall    += recall
            total_f1        += f1
            n_batches       += 1

    print("Evaluation Results")
    print("------------------")
    print(f"Dice Score : {total_dice      / n_batches:.4f}")
    print(f"IoU        : {total_iou       / n_batches:.4f}")
    print(f"Precision  : {total_precision / n_batches:.4f}")
    print(f"Recall     : {total_recall    / n_batches:.4f}")
    print(f"F1 Score   : {total_f1        / n_batches:.4f}")


if __name__ == "__main__":
    main()
