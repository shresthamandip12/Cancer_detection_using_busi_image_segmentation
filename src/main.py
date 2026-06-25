import os
import random
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

import image_upload as iu
import segmentation_dataset as sd
import bnn_implementation as bnimpl

from evaluation import evaluate_dataset
from transform import train_transform, val_transform


# =========================================================
# SETTINGS
# =========================================================
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 150
BATCH_SIZE = 4
MC_PASSES = 10
THRESHOLD = 0.5
POSTPROCESS_MIN_SIZE = 10
ROI_CROP_SIZE = 160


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
RESULT_DIR = os.path.join(BASE_DIR, "results_spatial_roi_baseline")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "spatial_roi_baseline_seed_42.pth")

print("\n========== RUN MODE ==========")
print("Run tag            : spatial_roi_baseline")
print(f"Device             : {DEVICE}")
print(f"Model path         : {MODEL_PATH}")
print(f"Result dir         : {RESULT_DIR}")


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
# BASELINE SAMPLER ONLY
# =========================================================
sampler = bnimpl.create_weighted_sampler(train_dataset)
print("Using spatial ROI baseline sampler.")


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
model = bnimpl.build_model(device=DEVICE)

if os.path.exists(MODEL_PATH):
    print(f"\nLoading model: {MODEL_PATH}")
    model = bnimpl.load_model_weights(model, MODEL_PATH, DEVICE)
else:
    print("\nTraining spatial ROI baseline model...")

    model, train_history, val_history = bnimpl.train_segmentation(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        epochs=EPOCHS,
        lr=1e-4,
        save_path=MODEL_PATH,
        early_stopping_patience=12,
        roi_crop_size=ROI_CROP_SIZE,
    )


# =========================================================
# EVALUATION
# =========================================================
print("\n========== TEST EVALUATION ==========")

metrics = evaluate_dataset(
    model=model,
    test_loader=test_loader,
    device=DEVICE,
    mc_predict_fn=lambda _model, images, mc_passes=MC_PASSES: bnimpl.mc_dropout_predict(
        model,
        images,
        mc_passes=mc_passes,
        roi_crop_size=ROI_CROP_SIZE,
    ),
    threshold=THRESHOLD,
    mc_passes=MC_PASSES,
    save_dir=RESULT_DIR,
    show_cases=True,
    min_size=POSTPROCESS_MIN_SIZE,
    save_case_images=True,
    hard_metadata_path=None,
)

print("\n========== FINAL TEST METRICS ==========")
print(f"Dice            : {metrics['avg_dice']:.4f}")
print(f"IoU             : {metrics['avg_iou']:.4f}")
print(f"Acc             : {metrics['avg_acc']:.4f}")
print(f"Brier           : {metrics['avg_brier']:.4f}")
print(f"ECE             : {metrics['ece']:.4f}")
print(f"MCE             : {metrics['mce']:.4f}")
print(f"FG-ECE          : {metrics['fg_ece']:.4f}")
print(f"FG-MCE          : {metrics['fg_mce']:.4f}")
print(f"FullRangeFG-ECE : {metrics['fullrange_fg_ece']:.4f}")
print(f"FullRangeFG-MCE : {metrics['fullrange_fg_mce']:.4f}")