import os
import cv2
import numpy as np


def _strip_mask_suffix(filename: str) -> str:
    """
    Preserve the original experiment's mask naming rules.
    """

    stem = os.path.splitext(filename)[0].lower().strip()

    for suffix in ["_mask", "-mask", " mask"]:
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break

    return stem


def store_data(path, require_masks=False):
    """
    Original BUSI image-loading protocol.

    - Images are loaded in sorted order.
    - Primary masks are matched by filename.
    - Additional orphan masks are ignored.
    - Missing masks become zero masks, as in the original.
    - require_masks=True adds a safety check for lesion images.
    """

    valid_ext = (
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff",
    )

    image_files = {}
    mask_files = {}

    for filename in sorted(os.listdir(path)):

        if not filename.lower().endswith(valid_ext):
            continue

        stem = _strip_mask_suffix(filename)

        stem_raw = os.path.splitext(filename)[0].lower()

        is_mask = (
            "_mask" in stem_raw
            or "-mask" in stem_raw
            or " mask" in stem_raw
        )

        full_path = os.path.join(path, filename)

        if is_mask:
            mask_files[stem] = full_path
        else:
            image_files[stem] = full_path

    images = []
    masks = []

    paired_keys = sorted(image_files.keys())

    orphan_masks = sorted(
        set(mask_files.keys()) - set(image_files.keys())
    )

    if orphan_masks:
        print(
            f"[WARN] {os.path.basename(path)}: "
            f"ignoring {len(orphan_masks)} orphan masks"
        )

    for key in paired_keys:

        image_path = image_files[key]
        mask_path = mask_files.get(key)

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        image = image.astype(np.uint8)

        if mask_path is not None:

            mask = cv2.imread(
                mask_path,
                cv2.IMREAD_GRAYSCALE,
            )

            if mask is None:
                if require_masks:
                    raise ValueError(
                        f"Cannot read mask: {mask_path}"
                    )

                mask = np.zeros(
                    image.shape,
                    dtype=np.uint8,
                )

            else:

                if mask.shape != image.shape:
                    mask = cv2.resize(
                        mask,
                        (image.shape[1], image.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )

                mask = (mask > 127).astype(np.uint8)

        else:

            if require_masks:
                raise ValueError(
                    f"Missing primary mask: {image_path}"
                )

            mask = np.zeros(
                image.shape,
                dtype=np.uint8,
            )

        images.append(image)
        masks.append(mask)

    # Use the same object-array construction as the original.
    images = np.array(images, dtype=object)
    masks = np.array(masks, dtype=object)

    print(
        f"[INFO] {os.path.basename(path)} "
        f"-> paired images: {len(images)}, "
        f"masks: {len(masks)}"
    )

    return images, masks