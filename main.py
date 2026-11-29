import argparse
import csv
import json

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import (
    DataLoader,
    Subset,
)

import image_upload
import segmentation_dataset

from transform import (
    train_transform,
    val_transform,
)

from evaluation import evaluate_dataset

from spatial_calibration import (
    SpatialTemperatureScaler,
    fit_and_save_spatial_temperature,
    deterministic_predict_spatially_calibrated,
)

from core import (
    set_seed,
    sampler_for,
    make_model,
    train_model,
    predict,
)


# ============================================================
# CONFIGURATION
# ============================================================

CLASSES = [
    "benign",
    "malignant",
    "normal",
]

ARCHITECTURES = [
    "plain",
    "uniform",
    "custom",
]

SELECTIONS = [
    "val",
    "dice",
]

DEFAULT_SEEDS = [
    42,
    52,
    62,
    72,
    82,
]

ALL_MODELS = [
    f"cnn_{arch}_{selection}"
    for selection in SELECTIONS
    for arch in ARCHITECTURES
]


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=ALL_MODELS,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )

    parser.add_argument(
        "--assets",
        default="assets",
    )

    parser.add_argument(
        "--out",
        default="results",
    )

    parser.add_argument(
        "--split-file",
        default="fixed_split_indices.npz",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=150,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--train",
        action="store_true",
    )

    parser.add_argument(
        "--eval",
        action="store_true",
    )

    parser.add_argument(
        "--skip-existing",
        action="store_true",
    )

    parser.add_argument(
        "--spatial-calibration",
        action="store_true",
    )

    parser.add_argument(
        "--save-prediction-masks",
        action="store_true",
    )

    parser.add_argument(
        "--save-case-images",
        action="store_true",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--component-min-area",
        type=int,
        default=10,
    )

    return parser.parse_args()


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(assets):

    images_all = []
    masks_all = []
    labels_all = []

    for label, class_name in enumerate(CLASSES):

        folder = assets / class_name

        images, masks = image_upload.store_data(
            str(folder),
            require_masks=(class_name != "normal"),
        )

        for image, mask in zip(images, masks):

            if (
                class_name != "normal"
                and not np.any(np.asarray(mask) > 0)
            ):
                raise ValueError(
                    f"Empty lesion mask in {class_name}"
                )

            images_all.append(image)
            masks_all.append(mask)
            labels_all.append(label)

        print(
            f"{class_name}: {len(images)}"
        )

    X = np.empty(
        len(images_all),
        dtype=object,
    )

    Y = np.empty(
        len(masks_all),
        dtype=object,
    )

    for i in range(len(images_all)):
        X[i] = images_all[i]
        Y[i] = masks_all[i]

    labels = np.asarray(
        labels_all,
        dtype=np.int64,
    )

    print("Total:", len(X))

    if len(X) != 780:
        raise ValueError(
            f"Expected 780 BUSI images, found {len(X)}"
        )

    return X, Y, labels


# ============================================================
# LOAD FIXED SPLIT
# ============================================================

def load_split(path, labels):

    with np.load(path) as data:

        train_idx = np.asarray(
            data["train_idx"],
            dtype=np.int64,
        )

        val_idx = np.asarray(
            data["val_idx"],
            dtype=np.int64,
        )

        test_idx = np.asarray(
            data["test_idx"],
            dtype=np.int64,
        )

    combined = np.concatenate([
        train_idx,
        val_idx,
        test_idx,
    ])

    assert len(train_idx) == 546
    assert len(val_idx) == 117
    assert len(test_idx) == 117

    assert np.array_equal(
        np.sort(combined),
        np.arange(len(labels)),
    ), "Split indices are invalid or duplicated."

    print("\nFixed split:")
    print("Train:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Test:", len(test_idx))

    test_counts = np.bincount(
        labels[test_idx],
        minlength=3,
    )

    print(
        "Test class counts:",
        dict(zip(CLASSES, test_counts.tolist())),
    )

    return train_idx, val_idx, test_idx


# ============================================================
# EVALUATION
# ============================================================

def evaluate_one(
    model,
    test_loader,
    val_loader,
    device,
    run_dir,
    args,
    labels,
    indices,
):

    # --------------------------------------------------------
    # UNCALIBRATED
    # --------------------------------------------------------

    uncalibrated_dir = (
        run_dir / "evaluation_uncalibrated"
    )

    print("\nEvaluating uncalibrated predictions")

    raw_metrics = evaluate_dataset(
        model=model,
        test_loader=test_loader,
        device=device,
        mc_predict_fn=(
            lambda m, images, mc_passes=1:
            predict(m, images, mc_passes=1)
        ),
        threshold=args.threshold,
        mc_passes=1,
        save_dir=str(uncalibrated_dir),
        show_cases=False,
        min_size=10,
        save_case_images=args.save_case_images,
        hard_metadata_path=None,
        case_labels=labels,
        case_indices=indices,
        component_min_area=args.component_min_area,
        save_prediction_masks=args.save_prediction_masks,
    )

    print("Uncalibrated evaluation completed.")

    # --------------------------------------------------------
    # SPATIAL TEMPERATURE CALIBRATION
    # --------------------------------------------------------

    if not args.spatial_calibration:
        return raw_metrics, None

    print("\nFitting spatial temperature calibration")

    temperature_path = (
        run_dir / "spatial_temperature.json"
    )

    fit_and_save_spatial_temperature(
        model=model,
        val_loader=val_loader,
        device=device,
        save_path=str(temperature_path),
        prob_threshold=args.threshold,
        boundary_width=2,
    )

    scaler = SpatialTemperatureScaler.load(
        str(temperature_path),
        device=device,
    )

    # --------------------------------------------------------
    # CALIBRATED PREDICTIONS
    # --------------------------------------------------------

    calibrated_dir = (
        run_dir / "evaluation_calibrated"
    )

    print("\nEvaluating calibrated predictions")

    calibrated_metrics = evaluate_dataset(
        model=model,
        test_loader=test_loader,
        device=device,
        mc_predict_fn=(
            lambda m, images, mc_passes=1:
            deterministic_predict_spatially_calibrated(
                m,
                images,
                scaler,
            )
        ),
        threshold=args.threshold,
        mc_passes=1,
        save_dir=str(calibrated_dir),
        show_cases=False,
        min_size=10,
        save_case_images=args.save_case_images,
        hard_metadata_path=None,
        case_labels=labels,
        case_indices=indices,
        component_min_area=args.component_min_area,
        save_prediction_masks=args.save_prediction_masks,
    )

    print("Calibrated evaluation completed.")

    return raw_metrics, calibrated_metrics


# ============================================================
# METRIC EXPORT
# ============================================================

def numeric_metrics(metrics):

    result = {}

    if metrics is None:
        return result

    for key, value in metrics.items():

        if isinstance(
            value,
            (
                int,
                float,
                np.integer,
                np.floating,
            ),
        ):
            result[key] = float(value)

    return result


def save_json(path, data):

    with open(path, "w") as f:
        json.dump(
            data,
            f,
            indent=4,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    if not args.train and not args.eval:
        raise ValueError(
            "Specify --train and/or --eval"
        )

    root = Path(__file__).resolve().parent

    assets = Path(args.assets)

    if not assets.is_absolute():
        assets = root / assets

    output_dir = Path(args.out)

    if not output_dir.is_absolute():
        output_dir = root / output_dir

    split_file = Path(args.split_file)

    if not split_file.is_absolute():
        split_file = root / split_file

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("\n========== BUSI EXPERIMENT ==========")

    print("Device:", device)
    print("Models:", args.models)
    print("Seeds:", args.seeds)
    print("Output:", output_dir)

    # ========================================================
    # DATASET
    # ========================================================

    X, Y, labels = load_dataset(assets)

    train_idx, val_idx, test_idx = load_split(
        split_file,
        labels,
    )

    train_full = (
        segmentation_dataset.SegmentationDataset(
            X,
            Y,
            transform=train_transform,
        )
    )

    eval_full = (
        segmentation_dataset.SegmentationDataset(
            X,
            Y,
            transform=val_transform,
        )
    )

    train_dataset = Subset(
        train_full,
        train_idx,
    )

    val_dataset = Subset(
        eval_full,
        val_idx,
    )

    test_dataset = Subset(
        eval_full,
        test_idx,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    case_labels = [
        CLASSES[int(labels[idx])]
        for idx in test_idx
    ]

    case_indices = [
        int(idx)
        for idx in test_idx
    ]

    # ========================================================
    # SAVE CASE MAPPING
    # ========================================================

    with open(
        output_dir / "test_case_mapping.csv",
        "w",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "test_position",
            "source_index",
            "diagnosis",
        ])

        for position, idx in enumerate(test_idx):

            writer.writerow([
                position,
                int(idx),
                CLASSES[int(labels[idx])],
            ])

    # ========================================================
    # ALL INDEPENDENT RUNS
    # ========================================================

    for selection in SELECTIONS:

        phase = (
            "validation_loss"
            if selection == "val"
            else "validation_dice"
        )

        for architecture in ARCHITECTURES:

            model_name = (
                f"cnn_{architecture}_{selection}"
            )

            if model_name not in args.models:
                continue

            for seed in args.seeds:

                print("\n================================")
                print("MODEL:", model_name)
                print("SEED:", seed)
                print("================================")

                set_seed(seed)

                run_dir = (
                    output_dir
                    / phase
                    / model_name
                    / f"seed_{seed}"
                )

                run_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                checkpoint_path = (
                    run_dir / "best_model.pth"
                )

                # Construct the original weighted sampler BEFORE model
                # initialization so augmentation RNG is consumed in the
                # same order as in the original single-run script.
                train_loader = None
                if args.train and not (args.skip_existing and checkpoint_path.exists()):
                    train_loader = DataLoader(
                        train_dataset,
                        batch_size=args.batch_size,
                        sampler=sampler_for(train_dataset, seed=seed),
                        num_workers=0,
                    )

                model = make_model(device)

                # ============================================
                # TRAIN
                # ============================================

                if args.train:

                    if (
                        args.skip_existing
                        and checkpoint_path.exists()
                    ):

                        print(
                            "Using existing checkpoint:",
                            checkpoint_path,
                        )

                    else:

                        training_info = train_model(
                            model=model,
                            train_loader=train_loader,
                            val_loader=val_loader,
                            device=device,
                            mode=architecture,
                            checkpoint_path=checkpoint_path,
                            selection=selection,
                            epochs=args.epochs,
                            patience=args.patience,
                            lr=args.lr,
                        )

                        save_json(
                            run_dir / "training_info.json",
                            training_info,
                        )

                # ============================================
                # EVALUATE
                # ============================================

                if args.eval:

                    if not checkpoint_path.exists():
                        raise FileNotFoundError(
                            f"Checkpoint missing: "
                            f"{checkpoint_path}"
                        )

                    model.load_state_dict(
                        torch.load(
                            checkpoint_path,
                            map_location=device,
                            weights_only=True,
                        )
                    )

                    model.eval()

                    raw_metrics, calibrated_metrics = (
                        evaluate_one(
                            model=model,
                            test_loader=test_loader,
                            val_loader=val_loader,
                            device=device,
                            run_dir=run_dir,
                            args=args,
                            labels=case_labels,
                            indices=case_indices,
                        )
                    )

                    save_json(
                        run_dir / "metrics_uncalibrated.json",
                        numeric_metrics(raw_metrics),
                    )

                    if calibrated_metrics is not None:

                        save_json(
                            run_dir / "metrics_calibrated.json",
                            numeric_metrics(
                                calibrated_metrics
                            ),
                        )

    print("\n================================")
    print("ALL REQUESTED RUNS FINISHED")
    print("================================")


if __name__ == "__main__":
    main()