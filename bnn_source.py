import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
from tqdm import tqdm

def store_data(path):
    mask_images = []
    normal_images = []

    valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    for file in os.listdir(path):

        if not file.lower().endswith(valid_ext):
            continue  # skip non-images

        file_path = os.path.join(path, file)
        img = cv2.imread(file_path, 0)
        img = cv2.resize(img,(256, 256))
        if img is None:
            print("Skipping unreadable file:", file_path)
            continue

        if "_mask" in file.lower():
            mask_images.append(img)
        else:
            normal_images.append(img)

    return normal_images, mask_images


#X, Y = store_data("assets/benign/")
# cv2.imshow('Image',Y[0])
# cv2.waitKey(0)
# cv2.destroyAllWindows()


# Convert to PyTorch dataset



