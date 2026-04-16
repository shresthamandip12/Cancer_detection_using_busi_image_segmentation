import os
import cv2
import numpy as np


def _strip_mask_suffix(filename: str) -> str:
    """
    Convert a mask filename to its base image stem.

    Examples
    --------
    abc_mask.png -> abc
    abc-mask.png -> abc
    abc mask.png -> abc
    abc.png      -> abc
    """
    stem = os.path.splitext(filename)[0].lower().strip()
    for suffix in ["_mask", "-mask", " mask"]:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def store_data(path):
    """
    Load paired grayscale images and masks from a folder.

    Rules
    -----
    - Files whose stem ends with '_mask', '-mask', or ' mask' are treated as masks.
    - Non-mask files are treated as images.
    - Images and masks are paired by normalized basename.
    - If a folder has images but no masks (e.g. normal class), zero masks are created.
    - Orphan masks are ignored.

    Returns
    -------
    normal_images : np.ndarray of shape (N,), dtype=object
        Array of 2D grayscale images with original sizes preserved.
    mask_images   : np.ndarray of shape (N,), dtype=object
        Array of 2D binary masks with original sizes preserved.
    """
    valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    image_files = {}
    mask_files = {}

    for file in sorted(os.listdir(path)):
        if not file.lower().endswith(valid_ext):
            continue

        stem = _strip_mask_suffix(file)
        stem_raw = os.path.splitext(file)[0].lower()

        is_mask = (
            "_mask" in stem_raw
            or "-mask" in stem_raw
            or " mask" in stem_raw
        )

        full_path = os.path.join(path, file)

        if is_mask:
            mask_files[stem] = full_path
        else:
            image_files[stem] = full_path

    normal_images = []
    mask_images = []

    paired_keys = sorted(image_files.keys())
    orphan_masks = sorted(set(mask_files.keys()) - set(image_files.keys()))

    if orphan_masks:
        print(
            f"[WARN] {os.path.basename(path)}: ignoring {len(orphan_masks)} orphan mask(s) with no matching image"
        )

    for key in paired_keys:
        img_path = image_files[key]
        mask_path = mask_files.get(key, None)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Skipping unreadable image: {img_path}")
            continue

        img = img.astype(np.uint8)
        normal_images.append(img)

        if mask_path is not None:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"Unreadable mask, using zero mask instead: {mask_path}")
                mask = np.zeros(img.shape, dtype=np.uint8)
            else:
                if mask.shape != img.shape:
                    mask = cv2.resize(
                        mask,
                        (img.shape[1], img.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                mask = (mask > 127).astype(np.uint8)
        else:
            mask = np.zeros(img.shape, dtype=np.uint8)

        mask_images.append(mask.astype(np.uint8))

    normal_images = np.array(normal_images, dtype=object)
    mask_images = np.array(mask_images, dtype=object)

    print(
        f"[INFO] {os.path.basename(path)} -> paired images: {len(normal_images)}, masks: {len(mask_images)}"
    )

    return normal_images, mask_images