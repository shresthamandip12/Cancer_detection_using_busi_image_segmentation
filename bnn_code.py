
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.ndimage import label

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


# ============================================================
# STEP 1: LOAD IMAGES + MASKS FROM 3 FOLDERS
# ============================================================

def load_folder(path, img_size=256):
    images = []
    masks = []

    for file in os.listdir(path):
        file_path = os.path.join(path, file)

        if not file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (img_size, img_size))

        if "_mask" in file.lower():
            masks.append(img)
        else:
            images.append(img)

    return np.array(images), np.array(masks)


# YOUR FOLDERS
X_benign,     Y_benign     = load_folder("assets/benign/")
X_normal,     Y_normal     = load_folder("assets/normal/")
X_malignant,  Y_malignant  = load_folder("assets/malignant/")

# Merge into one dataset
X = np.concatenate([X_benign, X_normal, X_malignant], axis=0)
Y = np.concatenate([Y_benign, Y_normal, Y_malignant], axis=0)

print("Images:", X.shape, "Masks:", Y.shape)


# ============================================================
# STEP 2: DATASET CLASS
# ============================================================

class SegmentationDataset(Dataset):

    def __init__(self, images, masks):
        self.images = images
        self.masks = masks

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx].astype(np.float32) / 255.0
        mask  = self.masks[idx].astype(np.float32) / 255.0

        image = torch.tensor(image).unsqueeze(0)
        mask  = torch.tensor(mask).unsqueeze(0)

        return image, mask


dataset = SegmentationDataset(X, Y)
data_loader = DataLoader(dataset, batch_size=4, shuffle=True)


# ============================================================
# STEP 3: BUILD BAYESIAN U-NET (MC-DROPOUT)
# ============================================================

model = smp.Unet(
    encoder_name="resnet34",
    in_channels=1,
    classes=1,
    decoder_dropout=0.3   # Bayesian Dropout
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)


# ============================================================
# STEP 4: LOSS + OPTIMIZER
# ============================================================

dice_loss = smp.losses.DiceLoss("binary")
bce_loss  = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)


# ============================================================
# EARLY STOPPING SETTINGS
# ============================================================

patience = 3
best_loss = float('inf')
counter = 0


# ============================================================
# STEP 5: TRAINING LOOP WITH EARLY STOPPING
# ============================================================

EPOCHS = 50   # early stopping will stop earlier

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, masks in tqdm(data_loader):

        images = images.to(device)
        masks = masks.to(device)

        preds = model(images)

        loss = 0.5*dice_loss(preds, masks) + 0.5*bce_loss(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    epoch_loss = total_loss / len(data_loader)
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss = {epoch_loss:.4f}")

    # EARLY STOPPING CHECK
    if epoch_loss < best_loss:
        best_loss = epoch_loss
        counter = 0
        print("   → Loss improved. Saving best model.")
        torch.save(model.state_dict(), "best_bnn_unet.pth")
    else:
        counter += 1
        print(f"   → No improvement. Patience counter: {counter}/{patience}")

        if counter >= patience:
            print("\nEARLY STOPPING ACTIVATED!")
            break


# ============================================================
# STEP 6: ENABLE DROPout DURING INFERENCE (MC-DROPOUT)
# ============================================================

def enable_dropout(model):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


# ============================================================
# STEP X: FEATURE EXTRACTION (RADIOMICS-LIKE)
# ============================================================

def extract_features(image, mask):
    mask = mask.astype(np.uint8)
    area = np.sum(mask)

    if area < 10:
        return [0]*7

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)

    perimeter = cv2.arcLength(contour, True)
    A = cv2.contourArea(contour)
    circularity = (4*np.pi*A)/(perimeter**2 + 1e-8)

    x,y,w,h = cv2.boundingRect(contour)
    extent = A / (w*h + 1e-8)

    hull = cv2.convexHull(contour)
    solidity = A / (cv2.contourArea(hull) + 1e-8)

    if len(contour) >= 5:
        ellipse = cv2.fitEllipse(contour)
        MA, ma = ellipse[1]
        eccentricity = np.sqrt(1 - (MA/ma)**2) if ma != 0 else 0
    else:
        eccentricity = 0

    mean_intensity = np.mean(image[mask==1])

    return [area, perimeter, circularity, extent, solidity, eccentricity, mean_intensity]


# ============================================================
# STEP X2: TRAIN MACHINE-LEARNING CLASSIFIER
# ============================================================

print("\nExtracting features for ML classifier...")

feature_list = []
label_list = []

model.eval()
enable_dropout(model)

for i in range(len(X)):

    img = X[i]
    true_label = 0 if i < len(X_benign) else 1 if i < len(X_benign)+len(X_normal) else 2

    inp = torch.tensor(img/255.0).unsqueeze(0).unsqueeze(0).float().to(device)
    pred_list = []

    for _ in range(10):
        with torch.no_grad():
            out = torch.sigmoid(model(inp))
            pred_list.append(out.cpu().numpy())

    pred_mask = np.array(pred_list).mean(axis=0)[0,0]
    pred_bin = (pred_mask > 0.5).astype(np.uint8)

    feats = extract_features(img, pred_bin)

    feature_list.append(feats)
    label_list.append(true_label)

X_feats = np.array(feature_list)
y_labels = np.array(label_list)

scaler = StandardScaler()
X_feats_scaled = scaler.fit_transform(X_feats)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_feats_scaled, y_labels)

print("ML classifier trained successfully!")


# ============================================================
# STEP X3: ML-BASED DIAGNOSIS FUNCTION
# ============================================================

def classify_tumor(image, mask):
    feats = extract_features(image, mask)
    feats_scaled = scaler.transform([feats])
    pred = clf.predict(feats_scaled)[0]

    return ["Benign", "Normal", "Malignant"][pred]


# ============================================================
# STEP 7: FINAL BNN PREDICTION (ON FIRST IMAGE)
# ============================================================

model.eval()
enable_dropout(model)

test_img = X[0]
test_mask = Y[0]

inp = torch.tensor(test_img/255.0).unsqueeze(0).unsqueeze(0).float().to(device)

MC_SAMPLES = 30
pred_list = []

for _ in range(MC_SAMPLES):
    with torch.no_grad():
        out = torch.sigmoid(model(inp))
        pred_list.append(out.cpu().numpy())

pred_array = np.array(pred_list)
pred_mean = pred_array.mean(axis=0)[0,0]
pred_var  = pred_array.var(axis=0)[0,0]
pred_bin  = (pred_mean > 0.5).astype(np.uint8)


# ============================================================
# STEP 8: ML DIAGNOSIS
# ============================================================

diagnosis = classify_tumor(test_img, pred_bin)
print("\n==============================")
print("  ML DIAGNOSIS :", diagnosis)
print("==============================\n")


# ============================================================
# STEP 9: PLOT RESULTS
# ============================================================

plt.figure(figsize=(15,4))
plt.subplot(1,4,1); plt.title("Original Image");     plt.imshow(test_img, cmap="gray")
plt.subplot(1,4,2); plt.title("Predicted Mask");     plt.imshow(pred_bin, cmap="gray")
plt.subplot(1,4,3); plt.title("Uncertainty Map");    plt.imshow(pred_var, cmap="hot")
plt.colorbar()
plt.subplot(1,4,4); plt.title(f"ML Diagnosis: {diagnosis}"); plt.imshow(pred_bin, cmap="gray")
plt.show()

