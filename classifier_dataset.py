import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

class ClassificationDataset(Dataset):
    def __init__(self, folders, labels, img_size=256):
        self.samples = []

        for folder, label in zip(folders, labels):
            for f in os.listdir(folder):
                if "_mask" not in f and f.lower().endswith((".png",".jpg",".jpeg")):
                    img_path = os.path.join(folder, f)
                    mask_path = os.path.join(folder, f.replace(".png","_mask.png"))

                    if not os.path.exists(mask_path):
                        continue

                    self.samples.append((img_path, mask_path, label))

        self.img_size = img_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        img_path, mask_path, label = self.samples[idx]

        # Load image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = img.astype(np.float32) / 255.0

        # Load mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.img_size, self.img_size))
        mask = mask.astype(np.float32) / 255.0

        img_t = torch.tensor(img).unsqueeze(0)
        mask_t = torch.tensor(mask).unsqueeze(0)

        # Combine into 2 channels
        combined = torch.cat([img_t, mask_t], dim=0)

        return combined, torch.tensor(label).long()
