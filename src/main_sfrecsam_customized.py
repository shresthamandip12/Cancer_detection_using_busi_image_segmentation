import os
import random
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

import image_upload as iu
import segmentation_dataset as sd
import sfrecsam_implementation as sfimpl

from evaluation import evaluate_dataset
from transform import train_transform, val_transform


# =========================================================
# SETTINGS
# =========================================================
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Paper used 400 epochs, batch size 4, lr 0.0005, 256x256.
# You can start smaller for testing, then set EPOCHS=400 for final run.
EPOCHS = 150
BATCH_SIZE = 4
THRESHOLD = 0.5
POSTPROCESS_MIN_SIZE = 10

# Keep this False if you want closer to SFRecSAM paper BUSI protocol.
# Their BUSI experiment used benign + malignant only, not normal.
INCLUDE_NORMAL = True

# Official repo path after cloning:
SFRECSAM_REPO = os.path.join("external", "SFRecSAM")

# Optional checkpoint. Use authors' checkpoint or SAM ViT-B checkpoint if available.
# Leave None if you do not have it, but then it is NOT the exact paper initialization.
SFRECSAM_INIT_CKPT = None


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
RESULT_DIR = os.path.join(BASE_DIR, "results_sfrecsam")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "sfrecsam_seed_42.pth")

print("\n========== RUN MODE ==========")
print("Run tag            : sfrecsam_fair_comparison")
print(f"Device             : {DEVICE}")
print(f"Model path         : {MODEL_PATH}")
print(f"Result dir         : {RESULT_DIR}")
print(f"Include normal     : {INCLUDE_NORMAL}")
print(f"SFRecSAM repo      : {SFRECSAM_REPO}")
print(f"Init checkpoint    : {SFRECSAM_INIT_CKPT}")


# =========================================================
# LOAD DATA
# =========================================================
X_benign, Y_benign = iu.store_data(os.path.join(ASSET_PATH, "benign"))
X_malign, Y_malign = iu.store_data(os.path.join(ASSET_PATH, "malignant"))

print("benign :", len(X_benign))
print("malign :", len(X_malign))

X_list = list(X_benign) + list(X_malign)
Y_list = list(Y_benign) + list(Y_malign)
labels_list = [0] * len(X_benign) + [1] * len(X_malign)

if INCLUDE_NORMAL:
    X_normal, Y_normal = iu.store_data(os.path.join(ASSET_PATH, "normal"))
    print("normal :", len(X_normal))
    X_list += list(X_normal)
    Y_list += list(Y_normal)
    labels_list += [2] * len(X_normal)

X = np.array(X_list, dtype=object)
Y = np.array(Y_list, dtype=object)
labels = np.array(labels_list)


# =========================================================
# TRAIN / VAL / TEST SPLIT
# Same 70/15/15 split as your current pipeline for fair comparison.
# If you want paper split, change test_size to 0.20 then val/test 0.50 = 80/10/10.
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
# DATALOADERS
# =========================================================
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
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
model = sfimpl.build_model(
    device=DEVICE,
    sfrecsam_repo=SFRECSAM_REPO,
    sam_checkpoint=SFRECSAM_INIT_CKPT,
)

if os.path.exists(MODEL_PATH):
    print(f"\nLoading model: {MODEL_PATH}")
    model = sfimpl.load_model_weights(model, MODEL_PATH, DEVICE)
else:
    print("\nTraining SFRecSAM fair-comparison model...")
    model, train_history, val_history = sfimpl.train_segmentation(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        epochs=EPOCHS,
        lr=5e-4,
        save_path=MODEL_PATH,
        early_stopping_patience=15,
    )


# =========================================================
# EVALUATION
# =========================================================
print("\n========== TEST EVALUATION ==========")

metrics = evaluate_dataset(
    model=model,
    test_loader=test_loader,
    device=DEVICE,
    mc_predict_fn=lambda _model, images, mc_passes=1: sfimpl.deterministic_predict(
        model,
        images,
    ),
    threshold=THRESHOLD,
    mc_passes=1,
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
