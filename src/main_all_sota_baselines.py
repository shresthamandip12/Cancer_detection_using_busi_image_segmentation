import os
import random
import time
import csv

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from scipy.ndimage import binary_erosion, distance_transform_edt, label

import image_upload as iu
import segmentation_dataset as sd
from transform import train_transform, val_transform
from cnn_plain_implementation import SegmentationLoss, create_weighted_sampler

# IMPORTANT:
# This imports the actual models from your separate sota_models.py file
from sota_models import build_sota_model


# =========================================================
# GLOBAL SETTINGS
# =========================================================

SEED = 42

# Keep batch size 1 for transformer models on Mac
BATCH_SIZE = 1

# Use 2 first for testing, then increase to 50 or 150
EPOCHS = 50

LR = 1e-4
THRESHOLD = 0.5
POSTPROCESS_MIN_SIZE = 10
N_BINS = 15

ASSET_PATH = "../assets"

# Start with TransUNet first.
# Enable segformer only after installing transformers:
# python3 -m pip install transformers
MODELS_TO_RUN = [
    "transunet",
     "segformer",
]


# =========================================================
# SEED
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# DATA LOADING
# =========================================================

def make_loaders(asset_path):
    X_benign, Y_benign = iu.store_data(os.path.join(asset_path, "benign"))
    X_malign, Y_malign = iu.store_data(os.path.join(asset_path, "malignant"))
    X_normal, Y_normal = iu.store_data(os.path.join(asset_path, "normal"))

    print("\n========== DATA COUNT ==========")
    print("Benign   :", len(X_benign))
    print("Malignant:", len(X_malign))
    print("Normal   :", len(X_normal))

    X = np.array(
        list(X_benign) + list(X_malign) + list(X_normal),
        dtype=object,
    )

    Y = np.array(
        list(Y_benign) + list(Y_malign) + list(Y_normal),
        dtype=object,
    )

    labels = np.concatenate([
        np.zeros(len(X_benign)),
        np.ones(len(X_malign)),
        np.full(len(X_normal), 2),
    ])

    indices = np.arange(len(X))

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=labels,
        random_state=SEED,
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=labels[temp_idx],
        random_state=SEED,
    )

    train_full = sd.SegmentationDataset(
        X,
        Y,
        transform=train_transform,
    )

    eval_full = sd.SegmentationDataset(
        X,
        Y,
        transform=val_transform,
    )

    train_dataset = Subset(train_full, train_idx)
    val_dataset = Subset(eval_full, val_idx)
    test_dataset = Subset(eval_full, test_idx)

    sampler = create_weighted_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    print("\n========== DATA SPLIT ==========")
    print("Train:", len(train_dataset))
    print("Val  :", len(val_dataset))
    print("Test :", len(test_dataset))

    return train_loader, val_loader, test_loader


# =========================================================
# TRAINING HELPERS
# =========================================================

def dice_torch(preds, masks, smooth=1e-6):
    preds = preds.view(preds.size(0), -1)
    masks = masks.view(masks.size(0), -1)

    intersection = (preds * masks).sum(dim=1)
    union = preds.sum(dim=1) + masks.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (union + smooth)

    return dice.mean().item()


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()

    total_loss = 0.0

    for images, masks in loader:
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

        loss, _ = loss_fn(logits, masks)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate_one_epoch(model, loader, loss_fn, device):
    model.eval()

    total_loss = 0.0
    dice_scores = []

    for images, masks in loader:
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

        loss, _ = loss_fn(logits, masks)
        total_loss += loss.item()

        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()

        dice_scores.append(dice_torch(preds, masks))

    avg_loss = total_loss / max(len(loader), 1)
    avg_dice = float(np.mean(dice_scores)) if dice_scores else 0.0

    return avg_loss, avg_dice


# =========================================================
# PAPER METRICS
# =========================================================

EPS = 1e-8


def confusion_counts(pred, target):
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)

    tp = np.logical_and(pred == 1, target == 1).sum()
    tn = np.logical_and(pred == 0, target == 0).sum()
    fp = np.logical_and(pred == 1, target == 0).sum()
    fn = np.logical_and(pred == 0, target == 1).sum()

    return tp, tn, fp, fn


def dice_score(pred, target):
    intersection = np.logical_and(pred, target).sum()
    total = pred.sum() + target.sum()

    return (2.0 * intersection + EPS) / (total + EPS)


def iou_score(pred, target):
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()

    return (intersection + EPS) / (union + EPS)


def remove_small_components(mask, min_size=10):
    labeled, num = label(mask.astype(np.uint8))
    cleaned = np.zeros_like(mask, dtype=np.uint8)

    for component_id in range(1, num + 1):
        component = labeled == component_id

        if component.sum() >= min_size:
            cleaned[component] = 1

    return cleaned


def surface_distances(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)

    if pred.sum() == 0 and target.sum() == 0:
        return np.array([0.0])

    if pred.sum() == 0 or target.sum() == 0:
        return np.array([np.nan])

    pred_border = pred ^ binary_erosion(pred)
    target_border = target ^ binary_erosion(target)

    dt_target = distance_transform_edt(~target_border)
    dt_pred = distance_transform_edt(~pred_border)

    distances_pred_to_target = dt_target[pred_border]
    distances_target_to_pred = dt_pred[target_border]

    return np.concatenate([
        distances_pred_to_target,
        distances_target_to_pred,
    ])


def hd95_score(pred, target):
    distances = surface_distances(pred, target)

    if np.isnan(distances).any():
        return np.nan

    return np.percentile(distances, 95)


def assd_score(pred, target):
    distances = surface_distances(pred, target)

    if np.isnan(distances).any():
        return np.nan

    return np.mean(distances)


def brier_score(prob, target):
    return np.mean((prob - target) ** 2)


def calibration_errors(prob, target, n_bins=15):
    prob = prob.flatten()
    target = target.flatten()

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    mce = 0.0

    for i in range(n_bins):
        low = bin_edges[i]
        high = bin_edges[i + 1]

        if i == n_bins - 1:
            bin_mask = (prob >= low) & (prob <= high)
        else:
            bin_mask = (prob >= low) & (prob < high)

        if bin_mask.sum() == 0:
            continue

        confidence = prob[bin_mask].mean()
        accuracy = target[bin_mask].mean()

        gap = abs(accuracy - confidence)

        ece += (bin_mask.sum() / len(prob)) * gap
        mce = max(mce, gap)

    return ece, mce


def foreground_calibration_errors(prob, target, n_bins=15):
    prob = prob.flatten()
    target = target.flatten()

    fg_mask = target > 0.5

    if fg_mask.sum() == 0:
        return np.nan, np.nan

    return calibration_errors(prob[fg_mask], target[fg_mask], n_bins=n_bins)


@torch.no_grad()
def evaluate_for_paper(
    model,
    test_loader,
    device,
    threshold=0.5,
    min_size=10,
    n_bins=15,
    csv_path=None,
):
    model.eval()

    rows = []

    metric_lists = {
        "dice": [],
        "iou": [],
        "accuracy": [],
        "precision": [],
        "recall_sensitivity": [],
        "specificity": [],
        "brier": [],
        "ece": [],
        "mce": [],
        "fg_ece": [],
        "fg_mce": [],
        "hd95": [],
        "assd": [],
        "inference_time_sec": [],
    }

    for idx, batch in enumerate(test_loader):
        images, masks = batch

        images = images.to(device, dtype=torch.float32)
        masks = masks.to(device, dtype=torch.float32)

        start_time = time.time()
        logits = model(images)
        inference_time = time.time() - start_time

        if logits.shape[-2:] != masks.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        probs = torch.sigmoid(logits)

        prob_np = probs.detach().cpu().numpy()[0, 0]
        target_np = masks.detach().cpu().numpy()[0, 0]

        target_np = (target_np > 0.5).astype(np.uint8)
        pred_np = (prob_np >= threshold).astype(np.uint8)

        if min_size is not None and min_size > 0:
            pred_np = remove_small_components(pred_np, min_size=min_size)

        tp, tn, fp, fn = confusion_counts(pred_np, target_np)

        dice = dice_score(pred_np, target_np)
        iou = iou_score(pred_np, target_np)

        precision = (tp + EPS) / (tp + fp + EPS)
        recall = (tp + EPS) / (tp + fn + EPS)
        specificity = (tn + EPS) / (tn + fp + EPS)
        accuracy = (tp + tn + EPS) / (tp + tn + fp + fn + EPS)

        brier = brier_score(prob_np, target_np)
        ece, mce = calibration_errors(prob_np, target_np, n_bins=n_bins)
        fg_ece, fg_mce = foreground_calibration_errors(
            prob_np,
            target_np,
            n_bins=n_bins,
        )

        hd95 = hd95_score(pred_np, target_np)
        assd = assd_score(pred_np, target_np)

        row = {
            "case": f"case_{idx:04d}",
            "dice": dice,
            "iou": iou,
            "accuracy": accuracy,
            "precision": precision,
            "recall_sensitivity": recall,
            "specificity": specificity,
            "brier": brier,
            "ece": ece,
            "mce": mce,
            "fg_ece": fg_ece,
            "fg_mce": fg_mce,
            "hd95": hd95,
            "assd": assd,
            "inference_time_sec": inference_time,
        }

        rows.append(row)

        for key, value in row.items():
            if key == "case":
                continue

            if value is not None and not np.isnan(value):
                metric_lists[key].append(float(value))

    summary = {}

    for key, values in metric_lists.items():
        if len(values) == 0:
            summary[f"avg_{key}"] = np.nan
            summary[f"std_{key}"] = np.nan
        else:
            summary[f"avg_{key}"] = float(np.mean(values))
            summary[f"std_{key}"] = float(np.std(values))

    if csv_path is not None:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        summary_path = csv_path.replace(".csv", "_summary.csv")

        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "value"])
            writer.writeheader()

            for key, value in summary.items():
                writer.writerow({
                    "metric": key,
                    "value": value,
                })

    return summary


# =========================================================
# RUN ONE MODEL
# =========================================================

def run_single_model(model_name, train_loader, val_loader, test_loader, device):
    print("\n" + "=" * 70)
    print(f"STARTING MODEL: {model_name.upper()}")
    print("=" * 70)

    set_seed(SEED)

    model_dir = "saved_models_sota"
    result_dir = os.path.join("results_sota", model_name)

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    model_path = os.path.join(
        model_dir,
        f"{model_name}_seed_{SEED}.pth",
    )

    csv_path = os.path.join(
        result_dir,
        f"{model_name}_paper_metrics.csv",
    )

    # IMPORTANT:
    # This now uses your separate sota_models.py file.
    model = build_sota_model(model_name, device)

    loss_fn = SegmentationLoss(
        pos_weight=5.0,
        focal_alpha=0.8,
        focal_gamma=2.0,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=6,
    )

    best_val_loss = float("inf")
    patience_counter = 0
    early_stopping_patience = 12

    if os.path.exists(model_path):
        print("Existing checkpoint found. Loading:")
        print(model_path)
        model.load_state_dict(torch.load(model_path, map_location=device))

    else:
        print("Training new model...")

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device=device,
            )

            val_loss, val_dice = validate_one_epoch(
                model=model,
                loader=val_loader,
                loss_fn=loss_fn,
                device=device,
            )

            scheduler.step(val_loss)

            print(
                f"{model_name} | "
                f"Epoch [{epoch:03d}/{EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Dice: {val_dice:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                torch.save(model.state_dict(), model_path)
                print("Saved best checkpoint:", model_path)

            else:
                patience_counter += 1

            if patience_counter >= early_stopping_patience:
                print("Early stopping triggered.")
                break

    print(f"\nEvaluating {model_name} on test set...")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    summary = evaluate_for_paper(
        model=model,
        test_loader=test_loader,
        device=device,
        threshold=THRESHOLD,
        min_size=POSTPROCESS_MIN_SIZE,
        n_bins=N_BINS,
        csv_path=csv_path,
    )

    print(f"\n========== {model_name.upper()} FINAL TEST SUMMARY ==========")

    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nSaved case metrics:")
    print(csv_path)

    print("Saved summary:")
    print(csv_path.replace(".csv", "_summary.csv"))

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


# =========================================================
# SAVE COMBINED SUMMARY
# =========================================================

def save_combined_summary(all_results):
    os.makedirs("results_sota", exist_ok=True)

    combined_path = os.path.join(
        "results_sota",
        "combined_sota_summary.csv",
    )

    all_keys = set()

    for model_name, summary in all_results.items():
        all_keys.update(summary.keys())

    all_keys = sorted(list(all_keys))

    with open(combined_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow(["model"] + all_keys)

        for model_name, summary in all_results.items():
            row = [model_name]

            for key in all_keys:
                row.append(summary.get(key, ""))

            writer.writerow(row)

    print("\n========== COMBINED SUMMARY SAVED ==========")
    print(combined_path)


# =========================================================
# MAIN
# =========================================================

def main():
    set_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n========== AUTO SOTA BASELINE RUN ==========")
    print("Device:", device)
    print("Models to run:", MODELS_TO_RUN)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Asset path:", ASSET_PATH)

    train_loader, val_loader, test_loader = make_loaders(ASSET_PATH)

    all_results = {}

    for model_name in MODELS_TO_RUN:
        try:
            summary = run_single_model(
                model_name=model_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
            )

            all_results[model_name] = summary

        except Exception as e:
            print("\n" + "!" * 70)
            print(f"ERROR while running model: {model_name}")
            print(str(e))

            if model_name == "segformer":
                print("SegFormer failed.")
                print("If the error says transformers is missing, install it:")
                print("python3 -m pip install transformers")

            print("Continuing to next model if available.")
            print("!" * 70)

    if len(all_results) > 0:
        save_combined_summary(all_results)
    else:
        print("No model completed successfully. No combined summary created.")

    print("\nAll requested directly runnable SOTA baselines completed.")


if __name__ == "__main__":
    main()