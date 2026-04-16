import os
import random

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

import bnn_implementation as bnimpl
import image_upload as iu
import metricc_function as mf
import segmentation_dataset as sd
from bnn_implementation import MCDropoutAttentionUNet
from evaluation import (
    evaluate_segmentation,
    save_results_to_csv,
    summarize_improvements,
    plot_case_comparison,
    plot_uncertainty_case,
    plot_probability_difference_case,
    plot_reliability_diagram,
)
from transform import train_transform, val_transform


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_case_percentages(per_case_results):
    dice_scores = np.array([x["dice_raw"] for x in per_case_results], dtype=np.float32)

    total_cases = len(dice_scores)
    if total_cases == 0:
        return {
            "worst_count": 0,
            "mid_count": 0,
            "best_count": 0,
            "worst_pct": 0.0,
            "mid_pct": 0.0,
            "best_pct": 0.0,
        }

    worst_count = int(np.sum(dice_scores < 0.30))
    mid_count = int(np.sum((dice_scores >= 0.30) & (dice_scores < 0.70)))
    best_count = int(np.sum(dice_scores >= 0.70))

    return {
        "worst_count": worst_count,
        "mid_count": mid_count,
        "best_count": best_count,
        "worst_pct": 100.0 * worst_count / total_cases,
        "mid_pct": 100.0 * mid_count / total_cases,
        "best_pct": 100.0 * best_count / total_cases,
    }


def save_case_groups(per_case_results, result_dir, worst_k=5, best_k=5):
    sorted_cases = sorted(per_case_results, key=lambda x: x["dice_raw"])

    worst_cases = sorted_cases[: min(worst_k, len(sorted_cases))]
    best_cases = sorted_cases[-min(best_k, len(sorted_cases)):]

    for i, case in enumerate(worst_cases, start=1):
        plot_case_comparison(
            case,
            save_path=os.path.join(result_dir, f"worst_case_{i}_comparison.png"),
        )
        plot_uncertainty_case(
            case,
            save_path=os.path.join(result_dir, f"worst_case_{i}_uncertainty.png"),
        )
        plot_probability_difference_case(
            case,
            save_path=os.path.join(result_dir, f"worst_case_{i}_probability.png"),
        )

    best_cases = list(reversed(best_cases))
    for i, case in enumerate(best_cases, start=1):
        plot_case_comparison(
            case,
            save_path=os.path.join(result_dir, f"best_case_{i}_comparison.png"),
        )
        plot_uncertainty_case(
            case,
            save_path=os.path.join(result_dir, f"best_case_{i}_uncertainty.png"),
        )
        plot_probability_difference_case(
            case,
            save_path=os.path.join(result_dir, f"best_case_{i}_probability.png"),
        )


set_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_PATH = os.path.join(BASE_DIR, "..", "assets")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
RESULT_DIR = os.path.join(BASE_DIR, "thesis_results_ensemble_fp_suppression")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

MODEL_SEEDS = [42, 52, 62]
USE_ENSEMBLE = True
EPOCHS = 150
PATIENCE = 10

X_benign, Y_benign = iu.store_data(os.path.join(ASSET_PATH, "benign"))
X_malign, Y_malign = iu.store_data(os.path.join(ASSET_PATH, "malignant"))
X_normal, Y_normal = iu.store_data(os.path.join(ASSET_PATH, "normal"))

print("benign  :", len(X_benign), len(Y_benign))
print("malign  :", len(X_malign), len(Y_malign))
print("normal  :", len(X_normal), len(Y_normal))

X = np.array(list(X_benign) + list(X_malign) + list(X_normal), dtype=object)
Y = np.array(list(Y_benign) + list(Y_malign) + list(Y_normal), dtype=object)

labels_benign = np.zeros(len(X_benign), dtype=int)
labels_malign = np.ones(len(X_malign), dtype=int)
labels_normal = np.full(len(X_normal), 2, dtype=int)
labels_cls = np.concatenate([labels_benign, labels_malign, labels_normal], axis=0)

indices = np.arange(len(X))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    shuffle=True,
    stratify=labels_cls,
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    shuffle=True,
    stratify=labels_cls[temp_idx],
)

train_dataset_full = sd.SegmentationDataset(X, Y, transform=train_transform)
eval_dataset_full = sd.SegmentationDataset(X, Y, transform=val_transform)

train_dataset = Subset(train_dataset_full, train_idx)
val_dataset = Subset(eval_dataset_full, val_idx)
test_dataset = Subset(eval_dataset_full, test_idx)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

print("\n========== DATA SUMMARY ==========")
print(f"Train dataset size      : {len(train_dataset)}")
print(f"Validation dataset size : {len(val_dataset)}")
print(f"Test dataset size       : {len(test_dataset)}")

models = []
best_thresholds = []

for model_num, seed in enumerate(MODEL_SEEDS, start=1):
    model_path = os.path.join(MODEL_DIR, f"seg_model_seed_{seed}.pth")

    if os.path.exists(model_path):
        print(f"\nModel {model_num} found. Loading from {model_path}")
        checkpoint = torch.load(model_path, map_location=device)

        model = MCDropoutAttentionUNet(dropout_p=0.2).to(device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            best_threshold = float(checkpoint.get("best_threshold", 0.50))
        else:
            model.load_state_dict(checkpoint)
            best_threshold = 0.50

        model.eval()
        model.best_threshold = best_threshold
    else:
        print(f"\nModel {model_num} not found. Training with seed {seed}...")
        model = bnimpl.train_segmentation(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=EPOCHS,
            model_path=model_path,
            dropout_p=0.2,
            learning_rate=1e-4,
            weight_decay=1e-5,
            patience=PATIENCE,
            seed=seed,
        )
        best_threshold = float(getattr(model, "best_threshold", 0.50))

    print(f"Loaded/Trained model threshold: {best_threshold:.2f}")
    models.append(model)
    best_thresholds.append(best_threshold)

if not USE_ENSEMBLE:
    models = [models[0]]
    raw_threshold = best_thresholds[0]
else:
    raw_threshold = float(np.mean(best_thresholds))

print("\n========== MODEL SETTINGS ==========")
print("Model type           : MCDropoutAttentionUNet")
print("Loss                 : CombinedSegBoundaryLoss + False Positive Suppression")
print("Evaluation mode      : ensemble raw segmentation + postprocess suppression")
print(f"Ensemble enabled     : {USE_ENSEMBLE}")
print(f"Seeds used           : {MODEL_SEEDS}")
print(f"Epochs               : {EPOCHS}")
print(f"Raw threshold used   : {raw_threshold:.2f}")

results = evaluate_segmentation(
    test_dataset=test_dataset,
    models=models,
    device=device,
    md=None,
    mf=mf,
    val_dataset=val_dataset,
    calibration_params=None,
    raw_threshold=raw_threshold,
)

save_results_to_csv(results, output_dir=RESULT_DIR)
summary = summarize_improvements(results)

plot_reliability_diagram(
    results,
    save_path=os.path.join(RESULT_DIR, "reliability_diagram.png"),
)

case_stats = compute_case_percentages(results["per_case_results"])

print("\n========== CASE PERCENTAGES ==========")
print(
    f"Worst cases (Dice < 0.30): {case_stats['worst_count']} / {summary['total_samples']} "
    f"= {case_stats['worst_pct']:.2f}%"
)
print(
    f"Mid cases (0.30 <= Dice < 0.70): {case_stats['mid_count']} / {summary['total_samples']} "
    f"= {case_stats['mid_pct']:.2f}%"
)
print(
    f"Best cases (Dice >= 0.70): {case_stats['best_count']} / {summary['total_samples']} "
    f"= {case_stats['best_pct']:.2f}%"
)

with open(os.path.join(RESULT_DIR, "case_percentages.txt"), "w") as f:
    f.write("========== CASE PERCENTAGES ==========\n")
    f.write(f"Ensemble enabled: {USE_ENSEMBLE}\n")
    f.write(f"Seeds used: {MODEL_SEEDS}\n")
    f.write(f"Epochs: {EPOCHS}\n")
    f.write(f"Raw threshold used: {raw_threshold:.2f}\n")
    f.write(
        f"Worst cases (Dice < 0.30): {case_stats['worst_count']} / {summary['total_samples']} "
        f"= {case_stats['worst_pct']:.2f}%\n"
    )
    f.write(
        f"Mid cases (0.30 <= Dice < 0.70): {case_stats['mid_count']} / {summary['total_samples']} "
        f"= {case_stats['mid_pct']:.2f}%\n"
    )
    f.write(
        f"Best cases (Dice >= 0.70): {case_stats['best_count']} / {summary['total_samples']} "
        f"= {case_stats['best_pct']:.2f}%\n"
    )

save_case_groups(
    results["per_case_results"],
    result_dir=RESULT_DIR,
    worst_k=5,
    best_k=5,
)

print("\n========== FINAL SUMMARY ==========")
print(f"Results saved to: {RESULT_DIR}")
print(f"Total test cases: {summary['total_samples']}")
print(f"Mean Dice: {summary['mean_dice']:.4f}")
print(f"Raw threshold used: {raw_threshold:.2f}")