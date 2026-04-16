import numpy as np
import torch
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    def __init__(self, images, masks, transform=None):
        self.images = np.asarray(images)
        self.masks = np.asarray(masks)
        self.transform = transform

        if len(self.images) != len(self.masks):
            raise ValueError("images and masks must have the same length")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32) / 255.0
        mask = (self.masks[idx] > 0).astype(np.float32)

        if img.ndim == 2:
            img = img[..., None]

        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]
        else:
            img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
            mask = torch.from_numpy(mask).float()

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        return img.float(), mask.float()
