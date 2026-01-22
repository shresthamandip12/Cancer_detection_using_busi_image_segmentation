import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
from tqdm import tqdm

import bnn_source as bn
import tumor_classifier
import spatial_calibration   # your GRF calibration file

device = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# DATASET
# ============================================================
class SegmentationDataset(Dataset):
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32) / 255.0
        mask = self.masks[idx].astype(np.float32) / 255.0
        return torch.tensor(img).unsqueeze(0), torch.tensor(mask).unsqueeze(0)


# ============================================================
# LOAD DATA
# ============================================================
X_benign,  Y_benign  = bn.store_data("assets/benign/")
X_malign,  Y_malign  = bn.store_data("assets/malignant/")
X_normal,  Y_normal  = bn.store_data("assets/normal/")

X = np.concatenate([X_benign, X_malign, X_normal])
Y = np.concatenate([Y_benign, Y_malign, Y_normal])

full_dataset = SegmentationDataset(X, Y)
train_size = int(0.8 * len(full_dataset))
test_size  = len(full_dataset) - train_size

train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)


# ============================================================
# LOAD TRAINED MODELS
# ============================================================
model = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(device)
model.load_state_dict(torch.load("best_bnn_unet.pth", map_location=device))
model.eval()

classifier = tumor_classifier.TumorClassifier().to(device)
classifier.load_state_dict(torch.load("best_classifier.pth", map_location=device))
classifier.eval()

print("Loaded trained models.\n")


# ============================================================
# METRIC FUNCTIONS
# ============================================================
def compute_metrics(pred, true):
    pred = pred.astype(np.uint8)
    true = true.astype(np.uint8)

    TP = np.sum((pred == 1) & (true == 1))
    TN = np.sum((pred == 0) & (true == 0))
    FP = np.sum((pred == 1) & (true == 0))
    FN = np.sum((pred == 0) & (true == 1))

    dice = (2*TP) / (2*TP + FP + FN + 1e-7)
    iou  = TP / (TP + FP + FN + 1e-7)
    acc  = (TP + TN) / (TP + TN + FP + FN + 1e-7)
    return dice, iou, acc


def compute_ece(prob_map, true_mask, bins=10):
    prob = prob_map.flatten()
    true = true_mask.flatten()
    edges = np.linspace(0, 1, bins + 1)
    ece = 0

    for i in range(bins):
        low, high = edges[i], edges[i + 1]
        mask = (prob > low) & (prob <= high)
        if mask.sum() == 0:
            continue
        acc = true[mask].mean()
        conf = prob[mask].mean()
        ece += abs(acc - conf) * (mask.sum() / len(prob))

    return ece


def compute_mce(prob_map, true_mask, bins=10):
    prob = prob_map.flatten()
    true = true_mask.flatten()
    edges = np.linspace(0, 1, bins + 1)
    mce = 0

    for i in range(bins):
        low, high = edges[i], edges[i + 1]
        mask = (prob > low) & (prob <= high)
        if mask.sum() == 0:
            continue
        acc = true[mask].mean()
        conf = prob[mask].mean()
        mce = max(mce, abs(acc - conf))

    return mce


def brier_score(prob_map, true_mask):
    return np.mean((prob_map - true_mask)**2)


# ============================================================
# MC-DROPOUT FUNCTIONS
# ============================================================
def enable_mc_dropout(model):
    for m in model.modules():
        if isinstance(m, nn.Dropout) or isinstance(m, nn.Dropout2d):
            m.train()


def mc_dropout(model, inp, passes=20):
    """Return posterior mean + variance maps."""
    model.eval()
    enable_mc_dropout(model)

    preds = []
    with torch.no_grad():
        for _ in range(passes):
            preds.append(torch.sigmoid(model(inp)).cpu().numpy()[0, 0])

    preds = np.array(preds)
    return preds.mean(axis=0), preds.var(axis=0)


# ============================================================
# EVALUATION LOOP
# ============================================================
print("\nEvaluating Raw BNN and Calibrated BNN (GRF)...\n")

raw_results = []
cal_results = []

plt.figure(figsize=(22, 50))

for idx in range(10):

    img, true_mask = test_dataset[idx]
    img_np  = img.squeeze().numpy()
    true_np = true_mask.squeeze().numpy()

    inp = img.unsqueeze(0).to(device)

    # ------------------ RAW BNN ------------------
    prob_raw, var_map = mc_dropout(model, inp)
    pred_raw = (prob_raw >= 0.5).astype(np.uint8)

    # ------------------ CALIBRATED ------------------
    prob_cal = spatial_calibration.spatial_calibration_grf(prob_raw, sigma=2.0)
    pred_cal = (prob_cal >= 0.5).astype(np.uint8)

    # ------------------ METRICS ------------------
    dice_raw, iou_raw, acc_raw = compute_metrics(pred_raw, true_np)
    dice_cal, iou_cal, acc_cal = compute_metrics(pred_cal, true_np)

    ece_raw = compute_ece(prob_raw, true_np)
    ece_cal = compute_ece(prob_cal, true_np)

    mce_raw = compute_mce(prob_raw, true_np)
    mce_cal = compute_mce(prob_cal, true_np)

    brier_raw = brier_score(prob_raw, true_np)
    brier_cal = brier_score(prob_cal, true_np)

    raw_results.append([dice_raw, ece_raw, mce_raw, brier_raw])
    cal_results.append([dice_cal, ece_cal, mce_cal, brier_cal])

    # ------------------ PRINT RESULTS ------------------
    print(f"\n===== SAMPLE {idx} =====")
    print(f"Dice: Raw={dice_raw:.4f} | Cal={dice_cal:.4f}")
    print(f"ECE : Raw={ece_raw:.4f} | Cal={ece_cal:.4f}")
    print(f"MCE : Raw={mce_raw:.4f} | Cal={mce_cal:.4f}")
    print(f"Brier: Raw={brier_raw:.4f} | Cal={brier_cal:.4f}")

    # ------------------ PLOTS ------------------
    plt.subplot(10, 5, 5*idx + 1)
    plt.imshow(img_np, cmap="gray")
    plt.title("Image")

    plt.subplot(10, 5, 5*idx + 2)
    plt.imshow(true_np, cmap="gray")
    plt.title("True Mask")

    plt.subplot(10, 5, 5*idx + 3)
    plt.imshow(pred_raw, cmap="gray")
    plt.title(f"Raw\nDice={dice_raw:.3f}")

    plt.subplot(10, 5, 5*idx + 4)
    plt.imshow(pred_cal, cmap="gray")
    plt.title(f"Calibrated\nDice={dice_cal:.3f}")

    plt.subplot(10, 5, 5*idx + 5)
    plt.imshow(var_map, cmap="hot")
    plt.title("Uncertainty")

plt.tight_layout()
plt.show()


# ============================================================
# SUMMARY PLOTS
# ============================================================
raw_results = np.array(raw_results)
cal_results = np.array(cal_results)

dice_raw, ece_raw, mce_raw, brier_raw = raw_results.T
dice_cal, ece_cal, mce_cal, brier_cal = cal_results.T

idxs = np.arange(10)

plt.figure(figsize=(18, 12))

# Dice
plt.subplot(2,2,1)
plt.plot(idxs, dice_raw, marker='o', label="Raw")
plt.plot(idxs, dice_cal, marker='o', label="Calibrated")
plt.title("Dice Comparison")
plt.legend()

# ECE
plt.subplot(2,2,2)
plt.plot(idxs, ece_raw, marker='o', label="Raw")
plt.plot(idxs, ece_cal, marker='o', label="Calibrated")
plt.title("ECE Comparison")
plt.legend()

# MCE
plt.subplot(2,2,3)
plt.plot(idxs, mce_raw, marker='o', label="Raw")
plt.plot(idxs, mce_cal, marker='o', label="Calibrated")
plt.title("MCE Comparison")
plt.legend()

# Brier
plt.subplot(2,2,4)
plt.plot(idxs, brier_raw, marker='o', label="Raw")
plt.plot(idxs, brier_cal, marker='o', label="Calibrated")
plt.title("Brier Score Comparison")
plt.legend()

plt.tight_layout()
plt.show()
