import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

IMAGE_SIZE = 320


def get_train_transform(image_size=IMAGE_SIZE):
    return A.Compose([
        A.Resize(image_size, image_size),

        A.HorizontalFlip(p=0.5),

        A.Affine(
            scale=(0.95, 1.05),
            translate_percent=(-0.04, 0.04),
            rotate=(-10, 10),
            shear=(-3, 3),
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
            p=0.5,
        ),

        A.RandomBrightnessContrast(
            brightness_limit=0.10,
            contrast_limit=0.10,
            p=0.25,
        ),

        A.GaussNoise(std_range=(0.02, 0.06), p=0.15),

        A.GaussianBlur(blur_limit=(3, 5), p=0.10),

        A.Normalize(mean=(0.5,), std=(0.5,)),
        ToTensorV2(),
    ])


def get_val_transform(image_size=IMAGE_SIZE):
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.5,), std=(0.5,)),
        ToTensorV2(),
    ])


train_transform = get_train_transform()
val_transform = get_val_transform()