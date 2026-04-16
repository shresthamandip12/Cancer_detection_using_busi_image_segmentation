import copy
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

import tumor_classifier as tumor_classifier


device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_classifier(
    X,
    Y,
    labels_cls,
    epochs=50,
    batch_size=8,
    model_path="image_classifier.pth",
    seed=42,
):
    set_seed(seed)

    cls_inputs = []
    for i in range(len(X)):
        img = torch.tensor(X[i], dtype=torch.float32).unsqueeze(0) / 255.0
        mask = torch.tensor((Y[i] > 0).astype(np.float32), dtype=torch.float32).unsqueeze(0)
        combined = torch.cat([img, mask], dim=0)
        cls_inputs.append(combined)

    cls_inputs = torch.stack(cls_inputs)
    cls_labels = torch.tensor(labels_cls, dtype=torch.long)

    indices = np.arange(len(cls_inputs))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=seed,
        shuffle=True,
        stratify=labels_cls,
    )

    train_dataset = TensorDataset(cls_inputs[train_idx], cls_labels[train_idx])
    val_dataset = TensorDataset(cls_inputs[val_idx], cls_labels[val_idx])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    classifier = tumor_classifier.TumorClassifier().to(device)

    class_counts = np.bincount(labels_cls)
    class_weights = len(labels_cls) / (len(class_counts) * np.maximum(class_counts, 1))
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)

    cls_optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        cls_optimizer, mode="min", factor=0.5, patience=3
    )
    cls_loss = nn.CrossEntropyLoss(weight=class_weights)

    best_val_acc = -1.0
    best_state = None
    wait_cls = 0
    patience_cls = 8
    completed_epochs = 0

    for epoch in range(epochs):
        classifier.train()
        train_total_loss = 0.0
        train_correct = 0

        for images, labels in train_loader:
            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            cls_optimizer.zero_grad(set_to_none=True)
            preds = classifier(images)
            loss = cls_loss(preds, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
            cls_optimizer.step()

            train_total_loss += loss.item()
            train_correct += (preds.argmax(dim=1) == labels).sum().item()

        avg_train_loss = train_total_loss / max(len(train_loader), 1)
        train_acc = train_correct / max(len(train_dataset), 1)

        classifier.eval()
        val_total_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, dtype=torch.float32)
                labels = labels.to(device, dtype=torch.long)
                preds = classifier(images)
                loss = cls_loss(preds, labels)
                val_total_loss += loss.item()
                val_correct += (preds.argmax(dim=1) == labels).sum().item()

        avg_val_loss = val_total_loss / max(len(val_loader), 1)
        val_acc = val_correct / max(len(val_dataset), 1)
        scheduler.step(avg_val_loss)
        completed_epochs += 1

        print(
            f"[CLS Epoch {epoch + 1}/{epochs}] "
            f"Train Loss={avg_train_loss:.4f} Train Acc={train_acc:.4f} | "
            f"Val Loss={avg_val_loss:.4f} Val Acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(classifier.state_dict())
            wait_cls = 0
            torch.save(best_state, model_path)
            print("✓ Improved — Best classifier saved by validation accuracy.")
        else:
            wait_cls += 1
            print(f"No improvement — patience {wait_cls}/{patience_cls}")
            if wait_cls >= patience_cls:
                print("EARLY STOPPING classifier")
                break

    if best_state is None:
        raise RuntimeError("Classifier training failed: no model state was saved.")

    classifier.load_state_dict(best_state)
    classifier.eval()

    total_cls_samples_trained_on = len(train_loader.dataset) * completed_epochs
    print("\n========== CLASSIFIER TRAINING SUMMARY ==========")
    print(f"Unique training samples: {len(train_loader.dataset)}")
    print(f"Completed epochs: {completed_epochs}")
    print(f"Total sample exposures during training: {total_cls_samples_trained_on}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    return classifier