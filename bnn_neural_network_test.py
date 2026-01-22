import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2

import bnn_source as bn
import tumor_classifier


# ============================================================
#  DATASET CLASS
# ============================================================
class SegmentationDataset(Dataset):
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img  = self.images[idx].astype(np.float32) / 255.0
        mask = self.masks[idx].astype(np.float32) / 255.0
        return torch.tensor(img).unsqueeze(0), torch.tensor(mask).unsqueeze(0)


# ============================================================
#  LOAD DATA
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

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False)

device = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
#  U-NET SEGMENTATION MODEL
# ============================================================
model = smp.Unet(
    encoder_name="resnet34",
    in_channels=1,
    classes=1
).to(device)

dice_loss = smp.losses.DiceLoss("binary")
bce_loss  = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# ============================================================
#  EARLY STOPPING FOR SEGMENTATION
# ============================================================
best_seg_loss = float("inf")
wait = 0
patience = 3
best_seg_path = "best_segmentation.pth"

EPOCHS = 20
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, masks in tqdm(train_loader):
        images, masks = images.to(device), masks.to(device)

        preds = model(images)
        loss = 0.5 * dice_loss(preds, masks) + 0.5 * bce_loss(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"[Seg Epoch {epoch+1}] Loss = {avg_loss:.4f}")

    if abs(avg_loss - best_seg_loss) < 1e-6:
        print("⚠ Loss unchanged → stopping early.")
        break

    if avg_loss < best_seg_loss:
        best_seg_loss = avg_loss
        wait = 0
        torch.save(model.state_dict(), best_seg_path)
        print("✓ Best model saved.")

    else:
        wait += 1
        print(f"No improvement — patience {wait}/{patience}")
        if wait >= patience:
            print("EARLY STOPPING (segmentation)")
            break

model.load_state_dict(torch.load(best_seg_path))
model.eval()


# ============================================================
#  CLASSIFIER DATA CREATION
# ============================================================
labels_benign = np.zeros(len(X_benign))
labels_malign = np.ones(len(X_malign))
labels_normal = np.ones(len(X_normal)) * 2

all_labels = np.concatenate([labels_benign, labels_malign, labels_normal]).astype(int)

cls_inputs = []
cls_labels = []

for i in range(len(X)):
    img  = torch.tensor(X[i].astype(np.float32) / 255.0).unsqueeze(0)
    mask = torch.tensor(Y[i].astype(np.float32) / 255.0).unsqueeze(0)
    combined = torch.cat([img, mask], dim=0)
    cls_inputs.append(combined)
    cls_labels.append(all_labels[i])

cls_inputs = torch.stack(cls_inputs)
cls_labels = torch.tensor(cls_labels)

cls_dataset = torch.utils.data.TensorDataset(cls_inputs, cls_labels)

train_cls_size = int(0.8 * len(cls_dataset))
test_cls_size  = len(cls_dataset) - train_cls_size

train_cls, test_cls = random_split(cls_dataset, [train_cls_size, test_cls_size])

cls_loader      = DataLoader(train_cls, batch_size=8, shuffle=True)
cls_test_loader = DataLoader(test_cls, batch_size=1, shuffle=False)

classifier = tumor_classifier.TumorClassifier().to(device)
cls_optimizer = torch.optim.Adam(classifier.parameters(), lr=0.0001)
cls_loss_fn = nn.CrossEntropyLoss()


# ============================================================
#  EARLY STOPPING — CLASSIFIER
# ============================================================
best_cls_loss = float("inf")
wait_cls = 0
patience_cls = 3
best_cls_path = "best_classifier.pth"

EPOCHS_CLS = 20
for epoch in range(EPOCHS_CLS):
    classifier.train()
    total = 0
    correct = 0

    for images, labels in cls_loader:
        images, labels = images.to(device), labels.to(device)

        preds = classifier(images)
        loss = cls_loss_fn(preds, labels)

        cls_optimizer.zero_grad()
        loss.backward()
        cls_optimizer.step()

        total += loss.item()
        correct += (preds.argmax(1) == labels).sum().item()

    avg_loss = total / len(cls_loader)
    acc = correct / len(train_cls)

    print(f"[CLS Epoch {epoch+1}] Loss={avg_loss:.4f} Acc={acc:.3f}")

    if abs(avg_loss - best_cls_loss) < 1e-6:
        print("⚠ Classifier loss unchanged → stopping early.")
        break

    if avg_loss < best_cls_loss:
        best_cls_loss = avg_loss
        wait_cls = 0
        torch.save(classifier.state_dict(), best_cls_path)
        print("✓ Best classifier saved.")

    else:
        wait_cls += 1
        print(f"No improvement — patience {wait_cls}/{patience_cls}")
        if wait_cls >= patience_cls:
            print("EARLY STOPPING classifier")
            break

classifier.load_state_dict(torch.load(best_cls_path))
classifier.eval()


# ============================================================
#  FUNCTIONS FOR METRICS
# ============================================================
def compute_metrics(pred, true):
    pred = pred.astype(np.uint8)
    true = true.astype(np.uint8)

    TP = np.sum((pred == 1) & (true == 1))
    TN = np.sum((pred == 0) & (true == 0))
    FP = np.sum((pred == 1) & (true == 0))
    FN = np.sum((pred == 0) & (true == 1))

    dice = (2 * TP) / (2 * TP + FP + FN + 1e-7)
    iou = TP / (TP + FP + FN + 1e-7)
    acc = (TP + TN) / (TP + TN + FP + FN + 1e-7)

    return dice, iou, acc


# ============================================================
#  CALIBRATION METRICS (ECE, MCE, BRIER)
# ============================================================
def compute_ece(prob_map, true_mask, n_bins=10):
    prob = prob_map.flatten()
    true = true_mask.flatten()
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower, upper = bins[i], bins[i+1]
        mask = (prob > lower) & (prob <= upper)

        if mask.sum() > 0:
            accuracy = np.mean(true[mask])
            confidence = np.mean(prob[mask])
            ece += (mask.sum() / len(prob)) * abs(accuracy - confidence)

    return ece


def compute_mce(prob_map, true_mask, n_bins=10):
    prob = prob_map.flatten()
    true = true_mask.flatten()
    bins = np.linspace(0, 1, n_bins + 1)
    mce = 0.0

    for i in range(n_bins):
        lower, upper = bins[i], bins[i+1]
        mask = (prob > lower) & (prob <= upper)

        if mask.sum() > 0:
            accuracy = np.mean(true[mask])
            confidence = np.mean(prob[mask])
            mce = max(mce, abs(accuracy - confidence))

    return mce


def brier_score(prob_map, true_mask):
    return np.mean((prob_map - true_mask)**2)


# ============================================================
#  MC-DROPOUT FUNCTIONS
# ============================================================
def enable_mc_dropout(model):
    for m in model.modules():
        if isinstance(m, nn.Dropout) or isinstance(m, nn.Dropout2d):
            m.train()

def mc_dropout_predict(model, inp, passes=20):
    model.eval()
    enable_mc_dropout(model)

    preds = []
    with torch.no_grad():
        for _ in range(passes):
            p = torch.sigmoid(model(inp)).cpu().numpy()[0, 0]
            preds.append(p)

    preds = np.array(preds)
    return preds.mean(axis=0), preds.var(axis=0)


# ============================================================
#  SHOW 10 SAMPLES WITH UNCERTAINTY + CLASSIFICATION
# ============================================================
print("\n========== Showing 10 Results ==========\n")

cls_names = ["Benign", "Malignant", "Normal"]
plt.figure(figsize=(15, 40))
results = []

for idx in range(min(10, len(test_dataset))):

    img, true_mask = test_dataset[idx]
    img_np  = img.squeeze().numpy()
    true_np = true_mask.squeeze().numpy()
    inp = img.unsqueeze(0).to(device)

    # 1️⃣ MC-Dropout Segmentation
    prob_mean, var_pred = mc_dropout_predict(model, inp, passes=20)
    pred_mask = (prob_mean >= 0.5).astype(np.uint8)

    # 2️⃣ Metrics
    dice, iou, acc = compute_metrics(pred_mask, true_np)
    mean_uncertainty = var_pred.mean()

    # Calibration metrics
    ece  = compute_ece(prob_mean, true_np)
    mce  = compute_mce(prob_mean, true_np)
    brier = brier_score(prob_mean, true_np)

    # Save results
    results.append([idx, dice, iou, acc, mean_uncertainty, ece, mce, brier])

    # 3️⃣ Classification
    mask_tensor = torch.tensor(pred_mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    combined = torch.cat([inp, mask_tensor], dim=1)

    with torch.no_grad():
        logits = classifier(combined)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    cls_label = np.argmax(probs)
    confidence = probs[cls_label]

    print(f"\nSample {idx}")
    print("------------------------------")
    print(f"Dice Score      : {dice:.4f}")
    print(f"IoU             : {iou:.4f}")
    print(f"Accuracy        : {acc:.4f}")
    print(f"Mean Uncertainty: {mean_uncertainty:.6f}")
    print(f"ECE             : {ece:.4f}")
    print(f"MCE             : {mce:.4f}")
    print(f"Brier Score     : {brier:.4f}")
    print(f"Classification  : {cls_names[cls_label]}")
    print(f"Confidence      : {confidence:.4f}")

    # 4️⃣ Plotting
    plt.subplot(10, 4, 4*idx + 1)
    plt.imshow(img_np, cmap="gray")
    plt.title(f"Image {idx}")

    plt.subplot(10, 4, 4*idx + 2)
    plt.imshow(true_np, cmap="gray")
    plt.title("True Mask")

    plt.subplot(10, 4, 4*idx + 3)
    plt.imshow(pred_mask, cmap="gray")
    plt.title(f"Pred Mask\nDice={dice:.3f}")

    plt.subplot(10, 4, 4*idx + 4)
    plt.imshow(var_pred, cmap="hot")
    plt.title(f"Uncertainty\nMean={mean_uncertainty:.4f}")

plt.tight_layout()
plt.show()


# ============================================================
#  PRINT SUMMARY TABLE
# ============================================================
print("\n===== SUMMARY (10 Samples) =====")
print("Index | Dice | IoU | Acc | Uncertainty | ECE | MCE | Brier")

for r in results:
    print(f"{r[0]}   {r[1]:.3f}   {r[2]:.3f}   {r[3]:.3f}   {r[4]:.4f}   {r[5]:.4f}   {r[6]:.4f}   {r[7]:.4f}")
