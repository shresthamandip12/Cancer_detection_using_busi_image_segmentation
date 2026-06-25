import os
import json
import random
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

import image_upload as iu
import segmentation_dataset as sd
import cnn_plain_implementation as cnnimpl

from evaluation import evaluate_dataset
from transform import train_transform, val_transform
from spatial_calibration import (
    fit_and_save_spatial_temperature,
    SpatialTemperatureScaler,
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

# Spatial calibration settings
SPATIAL_PROB_THRESHOLD = 0.5
SPATIAL_BOUNDARY_WIDTH = 2
SPATIAL_MAX_ITER = 100

# Toggle whether to also run uncalibrated evaluation
RUN_UNCALIBRATED_EVAL = True
RUN_SPATIAL_CALIBRATED_EVAL = True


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
# PATHS
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_PATH = os.path.join(BASE_DIR, "..", "assets")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

RESULT_ROOT = os.path.join(BASE_DIR, "results_plain_cnn_spatial_calibration")
UNCALIB_RESULT_DIR = os.path.join(RESULT_ROOT, "uncalibrated")
SPATIAL_RESULT_DIR = os.path.join(RESULT_ROOT, "spatially_calibrated")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_ROOT, exist_ok=True)
os.makedirs(UNCALIB_RESULT_DIR, exist_ok=True)
os.makedirs(SPATIAL_RESULT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "plain_cnn_baseline_seed_42.pth")
SPATIAL_CALIB_PATH = os.path.join(MODEL_DIR, "plain_cnn_baseline_seed_42_spatial_temperature.json")

print("\n========== RUN MODE ==========")
print("Run tag                    : plain_cnn_custom_boundary_spatial_calibration")
print(f"Device                     : {DEVICE}")
print(f"Model path                 : {MODEL_PATH}")
print(f"Spatial calibration path   : {SPATIAL_CALIB_PATH}")
print(f"Result root                : {RESULT_ROOT}")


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


# =========================================================
# CLASS LABELS (for stratify)
# =========================================================
labels_benign = np.zeros(len(X_benign))
labels_malign = np.ones(len(X_malign))
labels_normal = np.full(len(X_normal), 2)
labels = np.concatenate([labels_benign, labels_malign, labels_normal])


# =========================================================
# TRAIN / VAL / TEST SPLIT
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


# =========================================================
# DATASETS
# =========================================================
train_dataset_full = sd.SegmentationDataset(X, Y, transform=train_transform)
eval_dataset_full = sd.SegmentationDataset(X, Y, transform=val_transform)

train_dataset = Subset(train_dataset_full, train_idx)
val_dataset = Subset(eval_dataset_full, val_idx)
test_dataset = Subset(eval_dataset_full, test_idx)


# =========================================================
# BASELINE SAMPLER
# =========================================================
sampler = cnnimpl.create_weighted_sampler(train_dataset)
print("Using customized uncertainty-weighted boundary-aware CNN sampler.")


# =========================================================
# DATALOADERS
# =========================================================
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

print("\n========== DATA SUMMARY ==========")
print("Train:", len(train_dataset))
print("Val  :", len(val_dataset))
print("Test :", len(test_dataset))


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
# OPTIONAL: UNCALIBRATED EVALUATION
# =========================================================
uncalib_metrics = None

if RUN_UNCALIBRATED_EVAL:
    print("\n========== UNCALIBRATED TEST EVALUATION ==========")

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
        save_dir=UNCALIB_RESULT_DIR,
        show_cases=True,
        min_size=POSTPROCESS_MIN_SIZE,
        save_case_images=True,
        hard_metadata_path=None,
    )

    print("\n========== UNCALIBRATED FINAL TEST METRICS ==========")
    print(f"Dice            : {uncalib_metrics['avg_dice']:.4f}")
    print(f"IoU             : {uncalib_metrics['avg_iou']:.4f}")
    print(f"Acc             : {uncalib_metrics['avg_acc']:.4f}")
    print(f"Brier           : {uncalib_metrics['avg_brier']:.4f}")
    print(f"ECE             : {uncalib_metrics['ece']:.4f}")
    print(f"MCE             : {uncalib_metrics['mce']:.4f}")
    print(f"FG-ECE          : {uncalib_metrics['fg_ece']:.4f}")
    print(f"FG-MCE          : {uncalib_metrics['fg_mce']:.4f}")
    print(f"FullRangeFG-ECE : {uncalib_metrics['fullrange_fg_ece']:.4f}")
    print(f"FullRangeFG-MCE : {uncalib_metrics['fullrange_fg_mce']:.4f}")


# =========================================================
# FIT / LOAD SPATIAL CALIBRATOR
# =========================================================
if os.path.exists(SPATIAL_CALIB_PATH):
    print(f"\nLoading spatial calibrator: {SPATIAL_CALIB_PATH}")
    spatial_scaler = SpatialTemperatureScaler.load(SPATIAL_CALIB_PATH, device=DEVICE)

    spatial_stats = {
        "t_outside": float(spatial_scaler.t_outside.detach().cpu().item()),
        "t_boundary": float(spatial_scaler.t_boundary.detach().cpu().item()),
        "t_inside": float(spatial_scaler.t_inside.detach().cpu().item()),
        "loaded_from_file": True,
    }
else:
    print("\nFitting spatial calibrator on validation set...")
    spatial_stats = fit_and_save_spatial_temperature(
        model=model,
        val_loader=val_loader,
        device=DEVICE,
        save_path=SPATIAL_CALIB_PATH,
        prob_threshold=SPATIAL_PROB_THRESHOLD,
        boundary_width=SPATIAL_BOUNDARY_WIDTH,
        max_iter=SPATIAL_MAX_ITER,
    )
    spatial_scaler = SpatialTemperatureScaler.load(SPATIAL_CALIB_PATH, device=DEVICE)
    spatial_stats["loaded_from_file"] = False

print("\n========== SPATIAL CALIBRATION PARAMETERS ==========")
print(json.dumps(spatial_stats, indent=2))

with open(os.path.join(RESULT_ROOT, "spatial_calibration_stats.json"), "w") as f:
    json.dump(spatial_stats, f, indent=2)


# =========================================================
# SPATIALLY CALIBRATED EVALUATION
# =========================================================
spatial_metrics = None

if RUN_SPATIAL_CALIBRATED_EVAL:
    print("\n========== SPATIALLY CALIBRATED TEST EVALUATION ==========")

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
        save_dir=SPATIAL_RESULT_DIR,
        show_cases=True,
        min_size=POSTPROCESS_MIN_SIZE,
        save_case_images=True,
        hard_metadata_path=None,
    )

    print("\n========== SPATIALLY CALIBRATED FINAL TEST METRICS ==========")
    print(f"Dice            : {spatial_metrics['avg_dice']:.4f}")
    print(f"IoU             : {spatial_metrics['avg_iou']:.4f}")
    print(f"Acc             : {spatial_metrics['avg_acc']:.4f}")
    print(f"Brier           : {spatial_metrics['avg_brier']:.4f}")
    print(f"ECE             : {spatial_metrics['ece']:.4f}")
    print(f"MCE             : {spatial_metrics['mce']:.4f}")
    print(f"FG-ECE          : {spatial_metrics['fg_ece']:.4f}")
    print(f"FG-MCE          : {spatial_metrics['fg_mce']:.4f}")
    print(f"FullRangeFG-ECE : {spatial_metrics['fullrange_fg_ece']:.4f}")
    print(f"FullRangeFG-MCE : {spatial_metrics['fullrange_fg_mce']:.4f}")


# =========================================================
# SAVE SIMPLE COMPARISON SUMMARY
# =========================================================
comparison_summary = {
    "model_name": "Plain CNN + Customized Uncertainty-Weighted Boundary-Aware",
    "model_path": MODEL_PATH,
    "spatial_calibration_path": SPATIAL_CALIB_PATH,
    "uncalibrated_metrics": uncalib_metrics,
    "spatially_calibrated_metrics": spatial_metrics,
    "spatial_calibration_stats": spatial_stats,
}

with open(os.path.join(RESULT_ROOT, "uncalibrated_vs_spatially_calibrated_summary.json"), "w") as f:
    json.dump(comparison_summary, f, indent=2)

print("\nSaved summary to:")
print(os.path.join(RESULT_ROOT, "uncalibrated_vs_spatially_calibrated_summary.json"))
print("\nDone.")