import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import bnn_source as bn
from tqdm import tqdm
import tumor_classifier
import cv2
import spatial_calibration as sc

'''
Segmentation DataSet Class
This class is the DataSet for the Segmentation prediction 
Parameter:
images: list (numpy array)of Original Image
masks: list (numpay array) of mask Image

'''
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
#  LOAD DATA (FIXED SIZE 256×256)
# ============================================================
X_benign,  Y_benign  = bn.store_data("assets/benign/")
X_malign,  Y_malign  = bn.store_data("assets/malignant/")
X_normal,  Y_normal  = bn.store_data("assets/normal/")

X = np.concatenate([X_benign,  X_malign,  X_normal])
Y = np.concatenate([Y_benign,  Y_malign,  Y_normal])

dataset = SegmentationDataset(X, Y)
loader  = DataLoader(dataset, batch_size=4, shuffle=True)

device = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
#  SEGMENTATION MODEL (U-Net)
# ============================================================
model = smp.Unet(
    encoder_name="resnet34",
    in_channels=1,
    classes=1
).to(device)

dice_loss = smp.losses.DiceLoss("binary")
bce_loss  = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)


# ============================================================
#  EARLY STOPPING — SEGMENTATION
# ============================================================
best_seg_loss = float('inf')
patience = 3
wait = 0
best_seg_path = "best_segmentation.pth"

EPOCHS = 200
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, masks in tqdm(loader):
        images, masks = images.to(device), masks.to(device)

        preds = model(images)
        loss = 0.5 * dice_loss(preds, masks) + 0.5 * bce_loss(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"[Seg Epoch {epoch+1}] Loss = {avg_loss:.4f}")

    # EARLY STOPPING CHECK
    if avg_loss < best_seg_loss:
        best_seg_loss = avg_loss
        wait = 0
        torch.save(model.state_dict(), best_seg_path)
        print("✓ Improved — Best segmentation model saved.")
    else:
        wait += 1
        print(f"No improvement — patience {wait}/{patience}")

        if wait >= patience:
            print("EARLY STOPPING segmentation")
            break

# Restore best model
model.load_state_dict(torch.load(best_seg_path))
model.eval()


# ============================================================
# CLASSIFIER TRAINING DATASET (IMAGE + MASK)
# ============================================================
labels_benign = np.zeros(len(X_benign))
labels_malign = np.ones(len(X_malign))
labels_normal = np.ones(len(X_normal)) * 2

labels_cls = np.concatenate([labels_benign, labels_malign, labels_normal]).astype(int)

cls_inputs = []
cls_labels = []

for i in range(len(X)):
    img  = torch.tensor(X[i].astype(np.float32) / 255.0).unsqueeze(0)
    mask = torch.tensor(Y[i].astype(np.float32) / 255.0).unsqueeze(0)
    combined = torch.cat([img, mask], dim=0)  # (2,256,256)

    cls_inputs.append(combined)
    cls_labels.append(labels_cls[i])

cls_inputs = torch.stack(cls_inputs)
cls_labels = torch.tensor(cls_labels)

cls_dataset = torch.utils.data.TensorDataset(cls_inputs, cls_labels)
cls_loader  = DataLoader(cls_dataset, batch_size=8, shuffle=True)

classifier = tumor_classifier.TumorClassifier().to(device)
cls_optimizer = torch.optim.Adam(classifier.parameters(), lr=0.0001)
cls_loss = nn.CrossEntropyLoss()


# ============================================================
# EARLY STOPPING — CLASSIFIER
# ============================================================
best_cls_loss = float('inf')
wait_cls = 0
patience_cls = 3
best_cls_path = "best_classifier.pth"

EPOCHS_CLS = 200
for epoch in range(EPOCHS_CLS):
    classifier.train()
    total = 0
    correct = 0

    for images, labels in cls_loader:
        images, labels = images.to(device), labels.to(device)

        preds = classifier(images)
        loss = cls_loss(preds, labels)

        cls_optimizer.zero_grad()
        loss.backward()
        cls_optimizer.step()

        total += loss.item()
        correct += (preds.argmax(1) == labels).sum().item()

    avg_loss = total / len(cls_loader)
    acc = correct / len(cls_dataset)

    print(f"[CLS Epoch {epoch+1}] Loss={avg_loss:.4f} Acc={acc:.2f}")

    if avg_loss < best_cls_loss:
        best_cls_loss = avg_loss
        wait_cls = 0
        torch.save(classifier.state_dict(), best_cls_path)
        print("✓ Improved — Best classifier saved.")
    else:
        wait_cls += 1
        print(f"No improvement — patience {wait_cls}/{patience_cls}")

        if wait_cls >= patience_cls:
            print("EARLY STOPPING classifier")
            break

classifier.load_state_dict(torch.load(best_cls_path))
classifier.eval()


# ============================================================
# SEGMENTATION METRICS FUNCTION
# ============================================================
def compute_segmentation_metrics(pred, true):
    pred = pred.astype(np.uint8)
    true = true.astype(np.uint8)

    TP = np.sum((pred == 1) & (true == 1))
    TN = np.sum((pred == 0) & (true == 0))
    FP = np.sum((pred == 1) & (true == 0))
    FN = np.sum((pred == 0) & (true == 1))

    dice = (2 * TP) / (2 * TP + FP + FN + 1e-7)
    iou = TP / (TP + FP + FN + 1e-7)
    accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-7)
    error_rate = 1 - accuracy
    precision = TP / (TP + FP + 1e-7)
    recall = TP / (TP + FN + 1e-7)
    f1 = (2 * precision * recall) / (precision + recall + 1e-7)

    return {
        "Dice Score": dice,
        "IoU": iou,
        "Accuracy": accuracy,
        "Error Rate": error_rate,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


# ============================================================
# TEST PREDICTION
# ============================================================
test_img = X[0]
test_mask = Y[0]

inp = torch.tensor(test_img.astype(np.float32)/255.0).unsqueeze(0).unsqueeze(0).to(device)

with torch.no_grad():
    pred = torch.sigmoid(model(inp)).cpu().squeeze().numpy()

pred_bin = (pred > 0.5).astype(np.uint8)

# Input for classification
mask_tensor = torch.tensor(pred_bin, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
combined = torch.cat([inp, mask_tensor], dim=1)

with torch.no_grad():
    logits = classifier(combined)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

cls_names = ["Benign", "Malignant", "Normal"]
cls_label = np.argmax(probs)

print("\nDiagnosis:", cls_names[cls_label])
print("Confidence:", probs[cls_label])


# ============================================================
# SHOW SEGMENTATION METRICS
# ============================================================
metrics = compute_segmentation_metrics(pred_bin, test_mask)

print("\n================ SEGMENTATION METRICS ================\n")
for key, value in metrics.items():
    print(f"{key:12}: {value:.4f}")
print("\n=======================================================\n")
