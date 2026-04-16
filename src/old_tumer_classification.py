import numpy as np
import torch
import torch.nn as nn
import segmentation_dataset as sd

from torch.utils.data import DataLoader,random_split
import segmentation_models_pytorch as smp
import image_upload as iu
import tumor_classifier as tumor_classifier

device = "cuda" if torch.cuda.is_available() else "cpu"

def train_classifier(X, Y, labels_cls):

    # X_benign,  Y_benign  = iu.store_data("../assets/benign/")
    # X_malign,  Y_malign  = iu.store_data("../assets/malignant/")
    # X_normal,  Y_normal  = iu.store_data("../assets/normal/")

    # X = np.concatenate([X_benign, X_malign, X_normal])
    # Y = np.concatenate([Y_benign, Y_malign, Y_normal])

    # full_dataset = sd.SegmentationDataset(X, Y)
    # train_size = int(0.8 * len(full_dataset))
    # test_size  = len(full_dataset) - train_size

    # train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])
    # test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # labels_benign = np.zeros(len(X_benign))
    # labels_malign = np.ones(len(X_malign))
    # labels_normal = np.ones(len(X_normal)) * 2

    # labels_cls = np.concatenate([labels_benign, labels_malign, labels_normal]).astype(int)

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

    best_cls_loss = float('inf')
    wait_cls = 0
    patience_cls = 3
    best_cls_path = "image_classifier.pth"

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

    return classifier

