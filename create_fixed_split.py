import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

import image_upload

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"

CLASSES = ["benign", "malignant", "normal"]

SEED = 42

OUTPUT = ROOT / "fixed_split_indices.npz"


# ==========================================
# LOAD DATASET LABELS
# ==========================================

labels = []

print("\n========== LOADING DATASET ==========")

for class_id, class_name in enumerate(CLASSES):

    folder = ASSETS / class_name

    if not folder.exists():
        raise FileNotFoundError(
            f"Missing folder: {folder}"
        )

    images, masks = image_upload.store_data(
        str(folder),
        require_masks=(class_name != "normal")
    )

    labels.extend(
        [class_id] * len(images)
    )

    print(
        f"{class_name}: {len(images)} images"
    )

labels = np.array(labels)

indices = np.arange(len(labels))

print("\nTotal images:", len(labels))


# ==========================================
# STRATIFIED SPLIT
# ==========================================

# First split: 70% training, 30% remaining

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

# Second split:
# 15% validation and 15% testing

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=SEED,
    stratify=labels[temp_idx]
)


# ==========================================
# VERIFY
# ==========================================

print("\n========== SPLIT SIZES ==========")

print("Train:", len(train_idx))
print("Validation:", len(val_idx))
print("Test:", len(test_idx))


def print_distribution(name, idx):

    counts = np.bincount(
        labels[idx],
        minlength=3
    )

    print(f"\n{name} distribution:")

    for class_name, count in zip(
        CLASSES,
        counts
    ):
        print(f"  {class_name}: {count}")


print_distribution("TRAIN", train_idx)
print_distribution("VALIDATION", val_idx)
print_distribution("TEST", test_idx)


# ==========================================
# SAVE
# ==========================================

np.savez(
    OUTPUT,
    train_idx=train_idx,
    val_idx=val_idx,
    test_idx=test_idx
)

print("\nSaved fixed split:")
print(OUTPUT)