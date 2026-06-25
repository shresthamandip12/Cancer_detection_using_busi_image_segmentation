import os
import csv
import json
import time
import random
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

from sklearn.model_selection import train_test_split
from scipy.ndimage import distance_transform_edt, binary_erosion, label
from tqdm import tqdm

import image_upload as iu

from networks.vit_seg_modeling import VisionTransformer as ViT_seg
from networks.vit_seg_modeling import CONFIGS as CONFIGS_ViT


EPS = 1e-8


# =========================================================
# SEED
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# DATASET USING YOUR image_upload.py
# Expected structure:
# assets/
#   benign/
#   malignant/
#   normal/
# Each folder contains images and masks together.
# Masks can be image_mask.png, image-mask.png, or image mask.png
# =========================================================
class BUSITransUNetDataset(Dataset):
    def __init__(self, asset_path, img_size=320):
        self.asset_path = asset_path
        self.img_size = img_size

        self.images = []
        self.masks = []
        self.labels = []

        for cls in ["benign", "malignant", "normal"]:
            folder = os.path.join(asset_path, cls)

            if not os.path.exists(folder):
                print(f"[WARN] Missing folder: {folder}")
                continue

            imgs, msks = iu.store_data(folder)

            for img, msk in zip(imgs, msks):
                self.images.append(img)
                self.masks.append(msk)
                self.labels.append(cls)

        print(f"[INFO] Total dataset size: {len(self.images)}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        mask = self.masks[idx]

        img = self.resize_image(img, self.img_size)
        mask = self.resize_mask(mask, self.img_size)

        img = img.astype(np.float32) / 255.0
        mask = (mask > 0.5).astype(np.float32)

        img = torch.from_numpy(img).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)

        # Official TransUNet expects 3-channel input.
        img = img.repeat(3, 1, 1)

        # Match your normalization style.
        img = (img - 0.5) / 0.5

        return img, mask

    @staticmethod
    def resize_image(img, size):
        import cv2
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def resize_mask(mask, size):
        import cv2
        return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


# =========================================================
# STANDARD BASELINE LOSS
# No entropy loss.
# No boundary loss.
# No weighted sampler.
# =========================================================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets) + self.dice(logits, targets)


# =========================================================
# OFFICIAL TRANSUNET MODEL
# =========================================================
def build_official_transunet(img_size=320, vit_name="R50-ViT-B_16", num_classes=1):
    config_vit = CONFIGS_ViT[vit_name]
    config_vit.n_classes = num_classes
    config_vit.n_skip = 3

    if "R50" in vit_name:
        config_vit.patches.grid = (int(img_size / 16), int(img_size / 16))

    model = ViT_seg(
        config_vit,
        img_size=img_size,
        num_classes=num_classes,
    )

    return model


# =========================================================
# METRICS
# =========================================================
def compute_ece(probs, targets, n_bins=15, foreground_only=False):
    probs = probs.detach().cpu().numpy().reshape(-1)
    targets = targets.detach().cpu().numpy().reshape(-1)

    if foreground_only:
        fg = targets > 0.5
        if fg.sum() == 0:
            return 0.0, 0.0
        probs = probs[fg]
        targets = targets[fg]

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs < hi)

        if mask.sum() == 0:
            continue

        conf = probs[mask].mean()
        acc = targets[mask].mean()
        gap = abs(acc - conf)

        ece += (mask.sum() / len(probs)) * gap
        mce = max(mce, gap)

    return float(ece), float(mce)


def surface_distances(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)

    if pred.sum() == 0 and target.sum() == 0:
        return np.array([0.0])

    if pred.sum() == 0 or target.sum() == 0:
        return np.array([320.0])

    pred_border = pred ^ binary_erosion(pred)
    target_border = target ^ binary_erosion(target)

    dt_pred = distance_transform_edt(~pred_border)
    dt_target = distance_transform_edt(~target_border)

    dist_pred_to_target = dt_target[pred_border]
    dist_target_to_pred = dt_pred[target_border]

    return np.concatenate([dist_pred_to_target, dist_target_to_pred])


def remove_small_components(mask, min_size=10):
    labeled, n = label(mask)

    clean = np.zeros_like(mask)

    for i in range(1, n + 1):
        comp = labeled == i
        if comp.sum() >= min_size:
            clean[comp] = 1

    return clean


def compute_case_metrics(logits, targets, threshold=0.5, n_bins=15, min_size=10):
    probs = torch.sigmoid(logits)

    probs_np = probs.detach().cpu().numpy()[0, 0]
    target_np = targets.detach().cpu().numpy()[0, 0]

    pred_np = (probs_np > threshold).astype(np.uint8)
    pred_np = remove_small_components(pred_np, min_size=min_size)

    target_np = (target_np > 0.5).astype(np.uint8)

    pred_flat = pred_np.reshape(-1)
    target_flat = target_np.reshape(-1)

    tp = np.sum((pred_flat == 1) & (target_flat == 1))
    fp = np.sum((pred_flat == 1) & (target_flat == 0))
    fn = np.sum((pred_flat == 0) & (target_flat == 1))
    tn = np.sum((pred_flat == 0) & (target_flat == 0))

    dice = (2 * tp + EPS) / (2 * tp + fp + fn + EPS)
    iou = (tp + EPS) / (tp + fp + fn + EPS)
    acc = (tp + tn + EPS) / (tp + tn + fp + fn + EPS)
    precision = (tp + EPS) / (tp + fp + EPS)
    recall = (tp + EPS) / (tp + fn + EPS)
    specificity = (tn + EPS) / (tn + fp + EPS)

    brier = np.mean((probs_np.reshape(-1) - target_flat) ** 2)

    ece, mce = compute_ece(probs, targets, n_bins=n_bins, foreground_only=False)
    fg_ece, fg_mce = compute_ece(probs, targets, n_bins=n_bins, foreground_only=True)

    dists = surface_distances(pred_np, target_np)
    hd95 = float(np.percentile(dists, 95))
    assd = float(np.mean(dists))

    return {
        "dice": float(dice),
        "iou": float(iou),
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "brier": float(brier),
        "ece": float(ece),
        "mce": float(mce),
        "fg_ece": float(fg_ece),
        "fg_mce": float(fg_mce),
        "hd95": float(hd95),
        "assd": float(assd),
    }


# =========================================================
# TRAIN / VALIDATE
# =========================================================
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0

    for images, masks in tqdm(loader, desc="Train", leave=True):
        images = images.to(device, dtype=torch.float32)
        masks = masks.to(device, dtype=torch.float32)

        optimizer.zero_grad()

        logits = model(images)

        if logits.shape[-2:] != masks.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        loss = loss_fn(logits, masks)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    dice_scores = []

    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Val", leave=True):
            images = images.to(device, dtype=torch.float32)
            masks = masks.to(device, dtype=torch.float32)

            logits = model(images)

            if logits.shape[-2:] != masks.shape[-2:]:
                logits = F.interpolate(
                    logits,
                    size=masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            loss = loss_fn(logits, masks)
            total_loss += loss.item()

            metrics = compute_case_metrics(logits, masks)
            dice_scores.append(metrics["dice"])

    return total_loss / max(len(loader), 1), float(np.mean(dice_scores))


# =========================================================
# TEST
# =========================================================
def test_model(model, loader, device, output_csv, output_json):
    model.eval()

    rows = []
    inference_times = []

    with torch.no_grad():
        for case_id, (images, masks) in enumerate(tqdm(loader, desc="Test", leave=True)):
            images = images.to(device, dtype=torch.float32)
            masks = masks.to(device, dtype=torch.float32)

            start = time.time()
            logits = model(images)

            if logits.shape[-2:] != masks.shape[-2:]:
                logits = F.interpolate(
                    logits,
                    size=masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end = time.time()

            metrics = compute_case_metrics(logits, masks)
            metrics["case_id"] = case_id
            metrics["inference_time"] = end - start

            inference_times.append(end - start)
            rows.append(metrics)

    fieldnames = [
        "case_id",
        "dice",
        "iou",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "brier",
        "ece",
        "mce",
        "fg_ece",
        "fg_mce",
        "hd95",
        "assd",
        "inference_time",
    ]

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary = {
        "total_cases": len(rows),
        "avg_dice": float(np.mean([r["dice"] for r in rows])),
        "std_dice": float(np.std([r["dice"] for r in rows])),
        "avg_iou": float(np.mean([r["iou"] for r in rows])),
        "std_iou": float(np.std([r["iou"] for r in rows])),
        "avg_acc": float(np.mean([r["accuracy"] for r in rows])),
        "avg_precision": float(np.mean([r["precision"] for r in rows])),
        "avg_recall": float(np.mean([r["recall"] for r in rows])),
        "avg_specificity": float(np.mean([r["specificity"] for r in rows])),
        "avg_brier": float(np.mean([r["brier"] for r in rows])),
        "overall_ece": float(np.mean([r["ece"] for r in rows])),
        "overall_mce": float(np.max([r["mce"] for r in rows])),
        "overall_fg_ece": float(np.mean([r["fg_ece"] for r in rows])),
        "overall_fg_mce": float(np.max([r["fg_mce"] for r in rows])),
        "avg_hd95": float(np.mean([r["hd95"] for r in rows])),
        "avg_assd": float(np.mean([r["assd"] for r in rows])),
        "avg_inference_time": float(np.mean(inference_times)),
        "postprocess_min_size": 10,
    }

    summary["worst_cases_count"] = int(sum(r["dice"] < 0.50 for r in rows))
    summary["mild_cases_count"] = int(sum(0.50 <= r["dice"] < 0.70 for r in rows))
    summary["best_cases_count"] = int(sum(r["dice"] >= 0.70 for r in rows))

    summary["worst_cases_percentage"] = 100.0 * summary["worst_cases_count"] / len(rows)
    summary["mild_cases_percentage"] = 100.0 * summary["mild_cases_count"] / len(rows)
    summary["best_cases_percentage"] = 100.0 * summary["best_cases_count"] / len(rows)

    with open(output_json, "w") as f:
        json.dump(summary, f, indent=4)

    print("\nFinal Official TransUNet Test Summary")
    for k, v in summary.items():
        print(f"{k}: {v}")

    print(f"\nSaved case CSV: {output_csv}")
    print(f"Saved summary JSON: {output_json}")


# =========================================================
# MAIN
# =========================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--asset_path", type=str, default="../assets")
    parser.add_argument("--img_size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--vit_name", type=str, default="R50-ViT-B_16")
    parser.add_argument("--save_path", type=str, default="saved_models/official_transunet_busi.pth")
    parser.add_argument("--output_csv", type=str, default="official_transunet_case_metrics.csv")
    parser.add_argument("--output_json", type=str, default="official_transunet_summary.json")

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    dataset = BUSITransUNetDataset(
        asset_path=args.asset_path,
        img_size=args.img_size,
    )

    labels = dataset.labels
    indices = list(range(len(dataset)))

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=args.seed,
        stratify=labels,
    )

    temp_labels = [labels[i] for i in temp_idx]

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=args.seed,
        stratify=temp_labels,
    )

    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    test_set = Subset(dataset, test_idx)

    print(f"[INFO] Train: {len(train_set)}")
    print(f"[INFO] Val:   {len(val_set)}")
    print(f"[INFO] Test:  {len(test_set)}")

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = build_official_transunet(
        img_size=args.img_size,
        vit_name=args.vit_name,
        num_classes=1,
    ).to(device)

    loss_fn = BCEDiceLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=6,
    )

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    best_val_loss = float("inf")
    best_epoch = 0
    patience = 10
    no_improve = 0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
        )

        val_loss, val_dice = validate(
            model=model,
            loader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )

        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")
        print(f"Val Dice:   {val_dice:.4f}")
        print(f"LR:         {optimizer.param_groups[0]['lr']:.8f}")

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            no_improve = 0
            torch.save(model.state_dict(), args.save_path)
            print(f"[INFO] Saved best model: {args.save_path}")
        else:
            no_improve += 1
            print(f"[INFO] No improvement: {no_improve}/{patience}")

        if no_improve >= patience:
            print("[INFO] Early stopping triggered.")
            break

    print(f"\n[INFO] Loading best model from epoch {best_epoch}")
    model.load_state_dict(torch.load(args.save_path, map_location=device))

    test_model(
        model=model,
        loader=test_loader,
        device=device,
        output_csv=args.output_csv,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()