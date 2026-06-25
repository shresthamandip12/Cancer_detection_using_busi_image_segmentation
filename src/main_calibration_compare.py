import os
import json
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

import image_upload as iu
import segmentation_dataset as sd
import cnn_plain_implementation as cnnimpl

from evaluation_calibration import evaluate_dataset
from transform import train_transform, val_transform
from temp_scaling import (
    TemperatureScaler,
    fit_and_save_temperature,
    deterministic_predict_temperature_scaled,
)
from spatial_calibration import (
    SpatialTemperatureScaler,
    fit_and_save_spatial_temperature,
    deterministic_predict_spatially_calibrated,
)


# =========================================================
# SETTINGS
# =========================================================
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 150
BATCH_SIZE = 4
THRESHOLD = 0.5
POSTPROCESS_MIN_SIZE = 10

TEMP_MAX_ITER = 100

SPATIAL_PROB_THRESHOLD = 0.5
SPATIAL_BOUNDARY_WIDTH = 2
SPATIAL_MAX_ITER = 100

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_PATH = os.path.join(BASE_DIR, "..", "assets")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
RESULT_ROOT = os.path.join(BASE_DIR, "results_calibration_compare_custom_boundary")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_ROOT, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "plain_cnn_baseline_seed_42.pth")
TEMP_PATH = os.path.join(MODEL_DIR, "plain_cnn_baseline_seed_42_temperature.json")
SPATIAL_PATH = os.path.join(MODEL_DIR, "plain_cnn_baseline_seed_42_spatial_temperature.json")

UNCALIB_DIR = os.path.join(RESULT_ROOT, "uncalibrated")
TEMP_DIR = os.path.join(RESULT_ROOT, "temperature_scaled")
SPATIAL_DIR = os.path.join(RESULT_ROOT, "spatially_calibrated")
PLOTS_DIR = os.path.join(RESULT_ROOT, "plots")

for d in [UNCALIB_DIR, TEMP_DIR, SPATIAL_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)


# =========================================================
# SEED
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# =========================================================
# LOAD DATA
# =========================================================
X_benign, Y_benign = iu.store_data(os.path.join(ASSET_PATH, "benign"))
X_malign, Y_malign = iu.store_data(os.path.join(ASSET_PATH, "malignant"))
X_normal, Y_normal = iu.store_data(os.path.join(ASSET_PATH, "normal"))

print("benign :", len(X_benign))
print("malign :", len(X_malign))
print("normal :", len(X_normal))

X = np.array(list(X_benign) + list(X_malign) + list(X_normal), dtype=object)
Y = np.array(list(Y_benign) + list(Y_malign) + list(Y_normal), dtype=object)

labels_benign = np.zeros(len(X_benign))
labels_malign = np.ones(len(X_malign))
labels_normal = np.full(len(X_normal), 2)
labels = np.concatenate([labels_benign, labels_malign, labels_normal])


# =========================================================
# SPLIT
# =========================================================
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

print("\n========== DATA SPLIT ==========")
print("Train:", len(train_idx))
print("Val  :", len(val_idx))
print("Test :", len(test_idx))


# =========================================================
# DATASETS
# =========================================================
train_dataset_full = sd.SegmentationDataset(X, Y, transform=train_transform)
eval_dataset_full = sd.SegmentationDataset(X, Y, transform=val_transform)

train_dataset = Subset(train_dataset_full, train_idx)
val_dataset = Subset(eval_dataset_full, val_idx)
test_dataset = Subset(eval_dataset_full, test_idx)

sampler = cnnimpl.create_weighted_sampler(train_dataset)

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


# =========================================================
# MODEL
# =========================================================
model = cnnimpl.build_model(device=DEVICE)

if os.path.exists(MODEL_PATH):
    print(f"\nLoading model: {MODEL_PATH}")
    model = cnnimpl.load_model_weights(model, MODEL_PATH, DEVICE)
else:
    print("\nTraining customized uncertainty-weighted boundary-aware CNN...")
    model, train_history, val_history = cnnimpl.train_segmentation(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        epochs=EPOCHS,
        lr=1e-4,
        save_path=MODEL_PATH,
        early_stopping_patience=12,
    )


# =========================================================
# UNCALIBRATED
# =========================================================
print("\n========== UNCALIBRATED EVALUATION ==========")
uncalib_metrics = evaluate_dataset(
    model=model,
    test_loader=test_loader,
    device=DEVICE,
    mc_predict_fn=lambda _model, images, mc_passes=1: cnnimpl.deterministic_predict(
        model,
        images,
    ),
    threshold=THRESHOLD,
    mc_passes=1,
    save_dir=UNCALIB_DIR,
    show_cases=True,
    min_size=POSTPROCESS_MIN_SIZE,
    save_case_images=True,
    hard_metadata_path=None,
)


# =========================================================
# TEMPERATURE SCALING
# =========================================================
if os.path.exists(TEMP_PATH):
    print(f"\nLoading temperature scaler: {TEMP_PATH}")
    temp_scaler = TemperatureScaler.load(TEMP_PATH, device=DEVICE)
    temp_stats = {
        "temperature": float(temp_scaler.temperature.detach().cpu().item()),
        "loaded_from_file": True,
    }
else:
    print("\nFitting temperature scaler...")
    temp_stats = fit_and_save_temperature(
        model=model,
        val_loader=val_loader,
        device=DEVICE,
        save_path=TEMP_PATH,
        max_iter=TEMP_MAX_ITER,
    )
    temp_scaler = TemperatureScaler.load(TEMP_PATH, device=DEVICE)
    temp_stats["loaded_from_file"] = False

with open(os.path.join(RESULT_ROOT, "temperature_scaling_stats.json"), "w") as f:
    json.dump(temp_stats, f, indent=2)

print("\n========== TEMPERATURE SCALING STATS ==========")
print(json.dumps(temp_stats, indent=2))

print("\n========== TEMPERATURE-SCALED EVALUATION ==========")
temp_metrics = evaluate_dataset(
    model=model,
    test_loader=test_loader,
    device=DEVICE,
    mc_predict_fn=lambda _model, images, mc_passes=1: deterministic_predict_temperature_scaled(
        model,
        images,
        temp_scaler,
    ),
    threshold=THRESHOLD,
    mc_passes=1,
    save_dir=TEMP_DIR,
    show_cases=True,
    min_size=POSTPROCESS_MIN_SIZE,
    save_case_images=True,
    hard_metadata_path=None,
)


# =========================================================
# SPATIAL CALIBRATION
# =========================================================
if os.path.exists(SPATIAL_PATH):
    print(f"\nLoading spatial scaler: {SPATIAL_PATH}")
    spatial_scaler = SpatialTemperatureScaler.load(SPATIAL_PATH, device=DEVICE)
    spatial_stats = {
        "t_outside": float(spatial_scaler.t_outside.detach().cpu().item()),
        "t_boundary": float(spatial_scaler.t_boundary.detach().cpu().item()),
        "t_inside": float(spatial_scaler.t_inside.detach().cpu().item()),
        "loaded_from_file": True,
    }
else:
    print("\nFitting spatial temperature scaler...")
    spatial_stats = fit_and_save_spatial_temperature(
        model=model,
        val_loader=val_loader,
        device=DEVICE,
        save_path=SPATIAL_PATH,
        prob_threshold=SPATIAL_PROB_THRESHOLD,
        boundary_width=SPATIAL_BOUNDARY_WIDTH,
        max_iter=SPATIAL_MAX_ITER,
    )
    spatial_scaler = SpatialTemperatureScaler.load(SPATIAL_PATH, device=DEVICE)
    spatial_stats["loaded_from_file"] = False

with open(os.path.join(RESULT_ROOT, "spatial_scaling_stats.json"), "w") as f:
    json.dump(spatial_stats, f, indent=2)

print("\n========== SPATIAL SCALING STATS ==========")
print(json.dumps(spatial_stats, indent=2))

print("\n========== SPATIALLY CALIBRATED EVALUATION ==========")
spatial_metrics = evaluate_dataset(
    model=model,
    test_loader=test_loader,
    device=DEVICE,
    mc_predict_fn=lambda _model, images, mc_passes=1: deterministic_predict_spatially_calibrated(
        model,
        images,
        spatial_scaler,
    ),
    threshold=THRESHOLD,
    mc_passes=1,
    save_dir=SPATIAL_DIR,
    show_cases=True,
    min_size=POSTPROCESS_MIN_SIZE,
    save_case_images=True,
    hard_metadata_path=None,
)


# =========================================================
# SUMMARY TABLE
# =========================================================
summary_rows = [
    {
        "setting": "uncalibrated",
        "dice": float(uncalib_metrics["avg_dice"]),
        "iou": float(uncalib_metrics["avg_iou"]),
        "acc": float(uncalib_metrics["avg_acc"]),
        "brier": float(uncalib_metrics["avg_brier"]),
        "ece": float(uncalib_metrics["ece"]),
        "mce": float(uncalib_metrics["mce"]),
        "fg_ece": float(uncalib_metrics["fg_ece"]),
        "fg_mce": float(uncalib_metrics["fg_mce"]),
        "fullrange_fg_ece": float(uncalib_metrics["fullrange_fg_ece"]),
        "fullrange_fg_mce": float(uncalib_metrics["fullrange_fg_mce"]),
        "hd95": float(uncalib_metrics["hd95"]) if not np.isnan(uncalib_metrics["hd95"]) else np.nan,
        "assd": float(uncalib_metrics["assd"]) if not np.isnan(uncalib_metrics["assd"]) else np.nan,
        "best_cases_count": int(uncalib_metrics["best_cases_count"]),
        "mild_cases_count": int(uncalib_metrics["mild_cases_count"]),
        "worst_cases_count": int(uncalib_metrics["worst_cases_count"]),
        "dice_zero_cases": int(uncalib_metrics["dice_zero_cases"]),
        "false_positive_empty_cases": int(uncalib_metrics["false_positive_empty_cases"]),
    },
    {
        "setting": "temperature_scaled",
        "dice": float(temp_metrics["avg_dice"]),
        "iou": float(temp_metrics["avg_iou"]),
        "acc": float(temp_metrics["avg_acc"]),
        "brier": float(temp_metrics["avg_brier"]),
        "ece": float(temp_metrics["ece"]),
        "mce": float(temp_metrics["mce"]),
        "fg_ece": float(temp_metrics["fg_ece"]),
        "fg_mce": float(temp_metrics["fg_mce"]),
        "fullrange_fg_ece": float(temp_metrics["fullrange_fg_ece"]),
        "fullrange_fg_mce": float(temp_metrics["fullrange_fg_mce"]),
        "hd95": float(temp_metrics["hd95"]) if not np.isnan(temp_metrics["hd95"]) else np.nan,
        "assd": float(temp_metrics["assd"]) if not np.isnan(temp_metrics["assd"]) else np.nan,
        "best_cases_count": int(temp_metrics["best_cases_count"]),
        "mild_cases_count": int(temp_metrics["mild_cases_count"]),
        "worst_cases_count": int(temp_metrics["worst_cases_count"]),
        "dice_zero_cases": int(temp_metrics["dice_zero_cases"]),
        "false_positive_empty_cases": int(temp_metrics["false_positive_empty_cases"]),
    },
    {
        "setting": "spatially_calibrated",
        "dice": float(spatial_metrics["avg_dice"]),
        "iou": float(spatial_metrics["avg_iou"]),
        "acc": float(spatial_metrics["avg_acc"]),
        "brier": float(spatial_metrics["avg_brier"]),
        "ece": float(spatial_metrics["ece"]),
        "mce": float(spatial_metrics["mce"]),
        "fg_ece": float(spatial_metrics["fg_ece"]),
        "fg_mce": float(spatial_metrics["fg_mce"]),
        "fullrange_fg_ece": float(spatial_metrics["fullrange_fg_ece"]),
        "fullrange_fg_mce": float(spatial_metrics["fullrange_fg_mce"]),
        "hd95": float(spatial_metrics["hd95"]) if not np.isnan(spatial_metrics["hd95"]) else np.nan,
        "assd": float(spatial_metrics["assd"]) if not np.isnan(spatial_metrics["assd"]) else np.nan,
        "best_cases_count": int(spatial_metrics["best_cases_count"]),
        "mild_cases_count": int(spatial_metrics["mild_cases_count"]),
        "worst_cases_count": int(spatial_metrics["worst_cases_count"]),
        "dice_zero_cases": int(spatial_metrics["dice_zero_cases"]),
        "false_positive_empty_cases": int(spatial_metrics["false_positive_empty_cases"]),
    },
]

df = pd.DataFrame(summary_rows)

csv_path = os.path.join(RESULT_ROOT, "calibration_compare_summary.csv")
json_path = os.path.join(RESULT_ROOT, "calibration_compare_summary.json")
txt_path = os.path.join(RESULT_ROOT, "calibration_compare_summary.txt")

df.to_csv(csv_path, index=False)
with open(json_path, "w") as f:
    json.dump(summary_rows, f, indent=2)
with open(txt_path, "w") as f:
    f.write(df.to_string(index=False))

print("\n========== FINAL CALIBRATION COMPARISON ==========")
print(df.to_string(index=False))


# =========================================================
# DELTA VS UNCALIBRATED
# =========================================================
baseline = df[df["setting"] == "uncalibrated"].iloc[0]

delta_rows = []
for _, row in df.iterrows():
    if row["setting"] == "uncalibrated":
        continue
    delta_rows.append({
        "setting": row["setting"],
        "delta_dice": float(row["dice"] - baseline["dice"]),
        "delta_iou": float(row["iou"] - baseline["iou"]),
        "delta_acc": float(row["acc"] - baseline["acc"]),
        "delta_brier": float(row["brier"] - baseline["brier"]),
        "delta_ece": float(row["ece"] - baseline["ece"]),
        "delta_mce": float(row["mce"] - baseline["mce"]),
        "delta_fg_ece": float(row["fg_ece"] - baseline["fg_ece"]),
        "delta_fg_mce": float(row["fg_mce"] - baseline["fg_mce"]),
        "delta_hd95": float(row["hd95"] - baseline["hd95"]) if not (np.isnan(row["hd95"]) or np.isnan(baseline["hd95"])) else np.nan,
        "delta_assd": float(row["assd"] - baseline["assd"]) if not (np.isnan(row["assd"]) or np.isnan(baseline["assd"])) else np.nan,
    })

delta_df = pd.DataFrame(delta_rows)
delta_df.to_csv(os.path.join(RESULT_ROOT, "calibration_compare_delta_vs_uncalibrated.csv"), index=False)

print("\n========== DELTA VS UNCALIBRATED ==========")
print(delta_df.to_string(index=False))


# =========================================================
# SIMPLE IEEE-STYLE PLOTS
# =========================================================
def save_grouped_bar(df, metric_names, title, out_path):
    x = np.arange(len(df))
    width = 0.8 / len(metric_names)

    fig, ax = plt.subplots(figsize=(14, 7))

    for i, metric in enumerate(metric_names):
        offsets = x - 0.4 + width / 2 + i * width
        values = df[metric].values.astype(float)
        bars = ax.bar(offsets, values, width, label=metric.replace("_", " "))
        ax.bar_label(bars, fmt="%.4f", padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(df["setting"], rotation=12, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Metric value")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


save_grouped_bar(
    df,
    metric_names=["dice", "iou", "hd95", "assd"],
    title="Segmentation and boundary comparison",
    out_path=os.path.join(PLOTS_DIR, "segmentation_boundary_comparison.png"),
)

save_grouped_bar(
    df,
    metric_names=["brier", "ece", "fg_ece"],
    title="Calibration comparison",
    out_path=os.path.join(PLOTS_DIR, "calibration_comparison.png"),
)

save_grouped_bar(
    df,
    metric_names=["best_cases_count", "mild_cases_count", "worst_cases_count"],
    title="Case-group comparison",
    out_path=os.path.join(PLOTS_DIR, "case_group_comparison.png"),
)

save_grouped_bar(
    df,
    metric_names=["dice_zero_cases", "false_positive_empty_cases"],
    title="Failure comparison",
    out_path=os.path.join(PLOTS_DIR, "failure_comparison.png"),
)

print("\nSaved plots in:", PLOTS_DIR)
print("Saved summaries in:", RESULT_ROOT)
print("\nDone.")