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


# =============================
# SETTINGS
# =============================
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 150
BATCH_SIZE = 4
MC_PASSES = 10
THRESHOLD = 0.5

MODEL_SEEDS = [42, 52, 62]
USE_ENSEMBLE = True


# =============================
# SEED
# =============================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# =============================
# PATHS
# =============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_PATH = os.path.join(BASE_DIR, "..", "assets")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
RESULT_DIR = os.path.join(BASE_DIR, "results_spatial_uncertainty_guided")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# =============================
# LOAD DATA
# =============================
X_benign, Y_benign = iu.store_data(os.path.join(ASSET_PATH, "benign"))
X_malign, Y_malign = iu.store_data(os.path.join(ASSET_PATH, "malignant"))
X_normal, Y_normal = iu.store_data(os.path.join(ASSET_PATH, "normal"))

print("benign :", len(X_benign))
print("malign :", len(X_malign))
print("normal :", len(X_normal))

X = np.array(list(X_benign) + list(X_malign) + list(X_normal), dtype=object)
Y = np.array(list(Y_benign) + list(Y_malign) + list(Y_normal), dtype=object)


# =============================
# CLASS LABELS (for stratify)
# =============================
labels_benign = np.zeros(len(X_benign))
labels_malign = np.ones(len(X_malign))
labels_normal = np.full(len(X_normal), 2)
labels = np.concatenate([labels_benign, labels_malign, labels_normal])


# =============================
# TRAIN / VAL / TEST SPLIT
# =============================
indices = np.arange(len(X))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.3,
    stratify=labels,
    random_state=SEED,
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.5,
    stratify=labels[temp_idx],
    random_state=SEED,
)


# =============================
# DATASETS
# =============================
train_dataset_full = sd.SegmentationDataset(X, Y, transform=train_transform)
eval_dataset_full = sd.SegmentationDataset(X, Y, transform=val_transform)

train_dataset = Subset(train_dataset_full, train_idx)
val_dataset = Subset(eval_dataset_full, val_idx)
test_dataset = Subset(eval_dataset_full, test_idx)


# =============================
# SAMPLER (BALANCED)
# =============================
sampler = bnimpl.create_weighted_sampler(train_dataset)


# =============================
# DATALOADER
# =============================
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
print("Device:", DEVICE)


# =============================
# TRAIN / LOAD MODELS
# =============================
models = []

for seed in MODEL_SEEDS:
    set_seed(seed)

    model_path = os.path.join(MODEL_DIR, f"spatial_uncertainty_guided_seed_{seed}.pth")
    model = bnimpl.build_model(device=DEVICE)

    if os.path.exists(model_path):
        print(f"\nLoading model: {model_path}")
        model = bnimpl.load_model_weights(model, model_path, DEVICE)
    else:
        print(f"\nTraining model seed {seed}")

        model, train_history, val_history = bnimpl.train_segmentation(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=DEVICE,
            epochs=EPOCHS,
            lr=1e-4,
            save_path=model_path,
            early_stopping_patience=12,
        )

    models.append(model)


# =============================
# ENSEMBLE FUNCTION
# =============================
def ensemble_predict(models, images, mc_passes=10):
    probs_list = []
    vars_list = []
    entropy_list = []
    mi_list = []

    for model in models:
        mean_prob, var_map, predictive_entropy, mutual_info = bnimpl.mc_dropout_predict(
            model, images, mc_passes
        )

        probs_list.append(mean_prob)
        vars_list.append(var_map)
        entropy_list.append(predictive_entropy)
        mi_list.append(mutual_info)

    probs = torch.stack(probs_list).mean(0)
    vars_ = torch.stack(vars_list).mean(0)
    entropy = torch.stack(entropy_list).mean(0)
    mutual_info = torch.stack(mi_list).mean(0)

    return probs, vars_, entropy, mutual_info


# =============================
# WRAPPER
# =============================
def mc_wrapper(dummy_model, images, mc_passes=10):
    return ensemble_predict(models, images, mc_passes)


# =============================
# EVALUATION
# =============================
print("\n========== EVALUATION ==========")

metrics = evaluate_dataset(
    model=models[0],
    test_loader=test_loader,
    device=DEVICE,
    mc_predict_fn=mc_wrapper,
    threshold=THRESHOLD,
    mc_passes=MC_PASSES,
    save_dir=RESULT_DIR,
    show_cases=True,
)

print("\n========== FINAL ==========")
print(f"Dice  : {metrics['avg_dice']:.4f}")
print(f"IoU   : {metrics['avg_iou']:.4f}")
print(f"Acc   : {metrics['avg_acc']:.4f}")
print(f"Brier : {metrics['avg_brier']:.4f}")
print(f"ECE   : {metrics['ece']:.4f}")
print(f"MCE   : {metrics['mce']:.4f}")