"""Evaluate 30 existing BUSI checkpoints on the ORIGINAL fixed split.

Place this file in the project root alongside assets/ and MODELS_5_SEEDS/.
Keep the original evaluation.py, image_upload.py, segmentation_dataset.py,
transform.py, and spatial_calibration.py.

Never trains segmentation weights. Fits only validation-set temperatures.
"""

from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp

from torch.utils.data import DataLoader, Subset

import image_upload
from segmentation_dataset import SegmentationDataset
from transform import val_transform
from evaluation import evaluate_dataset

from spatial_calibration import (
    fit_and_save_spatial_temperature,
    SpatialTemperatureScaler,
    deterministic_predict_spatially_calibrated,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

ASSETS = ROOT / "assets"
MODELS_ROOT = ROOT / "MODELS_5_SEEDS"
OUT = ROOT / "results_30_models_FIXED_SPLIT"

SPLIT_CANDIDATES = [
    ROOT / "fixed_split_indices.npz",
    ROOT / "src" / "fixed_split_indices.npz",
]

SELECTIONS = ("VAL_DICE", "VAL_LOSS")
MODELS = ("PLAIN", "BALANCED", "PROPOSED")
SEEDS = (42, 52, 62, 72, 82)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MIN_SIZE = 10
COMPONENT_MIN_AREA = 10

SAVE_MASKS = True
SAVE_CASE_IMAGES = False

CLASS_NAMES = ("benign", "malignant", "normal")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# LOAD ORIGINAL BUSI DATASET
# ============================================================

def load_data():

    images = []
    masks = []
    labels = []

    for label, name in enumerate(CLASS_NAMES):

        folder = ASSETS / name

        if not folder.is_dir():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

        x, y = image_upload.store_data(
            str(folder),
            require_masks=name != "normal"
        )

        print(f"{name}: {len(x)}")

        for im, mask in zip(x, y):

            if name != "normal" and not np.any(
                np.asarray(mask) > 0
            ):
                raise ValueError(
                    f"Empty lesion mask in {name}"
                )

            images.append(im)
            masks.append(mask)
            labels.append(label)

    if len(images) != 780:
        raise ValueError(
            f"Expected 780 images; got {len(images)}."
        )

    X = np.empty(780, dtype=object)
    Y = np.empty(780, dtype=object)

    for i, (x, y) in enumerate(zip(images, masks)):
        X[i] = x
        Y[i] = y

    return X, Y, np.asarray(labels, dtype=np.int64)


# ============================================================
# LOAD ORIGINAL FIXED SPLIT
# ============================================================

def load_original_split(labels):

    paths = [
        p for p in SPLIT_CANDIDATES
        if p.is_file()
    ]

    if not paths:
        raise FileNotFoundError(
            "Original fixed_split_indices.npz not found."
        )

    split_path = paths[0]

    with np.load(split_path) as data:

        train = np.asarray(
            data["train_idx"],
            dtype=np.int64
        )

        val = np.asarray(
            data["val_idx"],
            dtype=np.int64
        )

        test = np.asarray(
            data["test_idx"],
            dtype=np.int64
        )

    if (len(train), len(val), len(test)) != (
        546, 117, 117
    ):
        raise ValueError(
            "Original split must contain 546/117/117 cases."
        )

    all_indices = np.concatenate(
        (train, val, test)
    )

    if not np.array_equal(
        np.sort(all_indices),
        np.arange(len(labels))
    ):
        raise ValueError(
            "Split contains missing, repeated, "
            "or invalid indices."
        )

    counts = []

    for name, indices in [
        ("train", train),
        ("val", val),
        ("test", test)
    ]:

        for class_id, diagnosis in enumerate(CLASS_NAMES):

            n = int(
                np.sum(labels[indices] == class_id)
            )

            counts.append({
                "split": name,
                "diagnosis": diagnosis,
                "count": n
            })

            print(
                f"{name:5s} {diagnosis:9s}: {n}"
            )

    pd.DataFrame(counts).to_csv(
        OUT / "dataset_split_counts.csv",
        index=False
    )

    pd.DataFrame({
        "test_order": range(len(test)),
        "source_index": test,
        "diagnosis": [
            CLASS_NAMES[x]
            for x in labels[test]
        ]
    }).to_csv(
        OUT / "test_case_manifest.csv",
        index=False
    )

    print("Original split loaded:", split_path)

    return train, val, test


# ============================================================
# LOAD SAVED MODEL
# ============================================================

def load_model(path):

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=1,
        classes=1
    )

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(state, dict) or not state:
        raise TypeError(
            f"Expected nonempty state_dict: {path}"
        )

    state = {
        k.removeprefix("model."): v
        for k, v in state.items()
    }

    model.load_state_dict(
        state,
        strict=True
    )

    return model.to(DEVICE).eval()


# ============================================================
# RAW PREDICTION
# ============================================================

@torch.no_grad()
def predict_raw(model, images, mc_passes=1):

    logits = model(images)

    p = torch.sigmoid(logits)

    entropy = -(
        p * torch.log(p + 1e-8)
        +
        (1 - p) * torch.log(1 - p + 1e-8)
    )

    return (
        p,
        torch.zeros_like(p),
        entropy,
        torch.zeros_like(p)
    )


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate(
    model,
    loader,
    selection,
    name,
    seed,
    mode,
    folder,
    test_indices,
    labels,
    scaler=None
):

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    if scaler is None:

        predictor = predict_raw

    else:

        predictor = (
            lambda m, x, mc_passes=1:
            deterministic_predict_spatially_calibrated(
                m, x, scaler
            )
        )

    metrics = evaluate_dataset(
        model=model,
        test_loader=loader,
        device=DEVICE,
        mc_predict_fn=predictor,
        threshold=0.5,
        mc_passes=1,
        save_dir=str(folder),
        show_cases=False,
        min_size=MIN_SIZE,
        save_case_images=SAVE_CASE_IMAGES,
        hard_metadata_path=None,
        case_labels=[
            CLASS_NAMES[labels[i]]
            for i in test_indices
        ],
        case_indices=test_indices.tolist(),
        component_min_area=COMPONENT_MIN_AREA,
        save_prediction_masks=SAVE_MASKS
    )

    summary = {
        k: float(v)
        for k, v in metrics.items()
        if isinstance(
            v,
            (int, float, np.number)
        )
        and not isinstance(v, bool)
    }

    summary.update(
        selection=selection,
        model=name,
        seed=seed,
        mode=mode
    )

    (
        folder / "metrics_compact.json"
    ).write_text(
        json.dumps(summary, indent=2)
    )

    cases = pd.read_csv(
        folder / "case_metrics.csv"
    )

    cases.insert(
        0, "selection", selection
    )

    cases.insert(
        1, "model", name
    )

    cases.insert(
        2, "seed", seed
    )

    cases.insert(
        3, "mode", mode
    )

    if len(cases) != len(test_indices):
        raise ValueError(
            f"Case count mismatch for "
            f"{selection}/{name}/{seed}/{mode}"
        )

    # ========================================================
    # IMPORTANT FIX:
    # evaluation.py sorts cases by Dice score.
    # Restore original loader order using sample_index.
    # ========================================================

    required_columns = {
        "sample_index",
        "source_index"
    }

    missing_columns = (
        required_columns - set(cases.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    sample_indices = cases[
        "sample_index"
    ].to_numpy(dtype=int)

    if not np.array_equal(
        np.sort(sample_indices),
        np.arange(len(test_indices))
    ):
        raise ValueError(
            "Missing or duplicated sample_index "
            "in case_metrics.csv."
        )

    # Restore original test-loader ordering.
    cases = (
        cases.sort_values(
            "sample_index",
            kind="stable"
        )
        .reset_index(drop=True)
    )

    actual_source_indices = cases[
        "source_index"
    ].to_numpy(dtype=int)

    if not np.array_equal(
        actual_source_indices,
        test_indices
    ):
        raise ValueError(
            "Source indices differ from the original "
            "fixed test split after reordering."
        )

    return summary, cases


# ============================================================
# GENERATE REVIEWER TABLES A1-A5
# ============================================================

def save_review_tables(summaries, cases):

    s = pd.DataFrame(summaries)

    c = pd.concat(
        cases,
        ignore_index=True
    )

    s.to_csv(
        OUT / "all_seed_results.csv",
        index=False
    )

    c.to_csv(
        OUT / "all_case_metrics.csv",
        index=False
    )

    lesion = c[
        c.diagnosis.isin(
            ("benign", "malignant")
        )
    ].copy()

    normal = c[
        c.diagnosis == "normal"
    ].copy()

    # ========================================================
    # A1: FIVE-SEED LESION DICE
    # ========================================================

    per_seed = lesion.groupby(
        ["selection", "model", "mode", "seed"],
        as_index=False
    ).agg(
        lesion_dice=("dice", "mean"),
        lesion_n=("dice", "size")
    )

    a1 = per_seed.groupby(
        ["selection", "model", "mode"],
        as_index=False
    ).agg(
        lesion_dice_mean=(
            "lesion_dice", "mean"
        ),
        lesion_dice_sd=(
            "lesion_dice", "std"
        ),
        n_seeds=(
            "seed", "nunique"
        )
    )

    a1.to_csv(
        OUT / "A1_five_seed_lesion_dice.csv",
        index=False
    )

    # ========================================================
    # A2: LESION HD95 / ASSD
    # ========================================================

    a2 = lesion.groupby(
        ["selection", "model", "mode", "seed"],
        as_index=False
    ).agg(
        lesion_hd95=("hd95", "mean"),
        lesion_assd=("assd", "mean"),
        hd95_valid=("hd95", "count"),
        assd_valid=("assd", "count"),
        empty_predictions=(
            "empty_lesion_prediction", "sum"
        ),
        n_lesions=("dice", "size")
    )

    a2.to_csv(
        OUT / "A2_lesion_hd95_assd.csv",
        index=False
    )

    # ========================================================
    # A3: PER-CASE DICE REGRESSIONS
    # ========================================================

    keys = [
        "selection",
        "seed",
        "mode",
        "source_index"
    ]

    proposed = lesion[
        lesion.model == "PROPOSED"
    ][
        keys + [
            "diagnosis",
            "dice",
            "empty_lesion_prediction"
        ]
    ].rename(
        columns={
            "dice": "proposed_dice",
            "empty_lesion_prediction":
                "proposed_empty"
        }
    )

    paired = []

    for baseline in (
        "PLAIN",
        "BALANCED"
    ):

        b = lesion[
            lesion.model == baseline
        ][
            keys + [
                "dice",
                "empty_lesion_prediction"
            ]
        ].rename(
            columns={
                "dice": "baseline_dice",
                "empty_lesion_prediction":
                    "baseline_empty"
            }
        )

        p = proposed.merge(
            b,
            on=keys,
            how="inner",
            validate="one_to_one"
        )

        if len(p) != len(proposed):
            raise ValueError(
                f"Missing paired lesion cases "
                f"for {baseline}"
            )

        p["baseline"] = baseline

        p["dice_difference"] = (
            p.proposed_dice
            -
            p.baseline_dice
        )

        p["regression_gt_0_2"] = (
            p.dice_difference < -0.20
        ).astype(int)

        p["baseline_recovers_proposed_empty"] = (
            (
                p.proposed_empty.astype(int)
                == 1
            )
            &
            (
                p.baseline_empty.astype(int)
                == 0
            )
        ).astype(int)

        paired.append(p)

    p = pd.concat(
        paired,
        ignore_index=True
    )

    p.to_csv(
        OUT / "A3_per_case_regressions.csv",
        index=False
    )

    p.groupby(
        [
            "selection",
            "seed",
            "mode",
            "baseline"
        ],
        as_index=False
    ).agg(
        regressions_gt_0_2=(
            "regression_gt_0_2", "sum"
        ),
        recovered_empty_cases=(
            "baseline_recovers_proposed_empty",
            "sum"
        ),
        n_cases=(
            "source_index", "size"
        )
    ).to_csv(
        OUT / "A3_regression_summary.csv",
        index=False
    )

    # ========================================================
    # A4: BENIGN / MALIGNANT PAIRED DICE
    # ========================================================

    p.to_csv(
        OUT / "A4_paired_per_case.csv",
        index=False
    )

    p.groupby(
        [
            "selection",
            "seed",
            "mode",
            "baseline",
            "diagnosis"
        ],
        as_index=False
    ).agg(
        mean_difference=(
            "dice_difference", "mean"
        ),
        sd_difference=(
            "dice_difference", "std"
        ),
        n_cases=(
            "source_index", "size"
        )
    ).to_csv(
        OUT /
        "A4_benign_malignant_paired_dice.csv",
        index=False
    )

    # ========================================================
    # A5: NORMAL IMAGE FALSE POSITIVES
    # ========================================================

    a5 = normal.groupby(
        ["selection", "model", "mode", "seed"],
        as_index=False
    ).agg(
        n_normal=(
            "source_index", "size"
        ),
        fp_cases=(
            "normal_fp_component_threshold",
            "sum"
        ),
        raw_components=(
            "raw_component_count",
            "sum"
        ),
        surviving_components=(
            "raw_surviving_component_count",
            "sum"
        )
    )

    a5["min_component_area"] = (
        COMPONENT_MIN_AREA
    )

    a5["fp_rate"] = (
        a5.fp_cases / a5.n_normal
    )

    a5.to_csv(
        OUT / "A5_normal_false_positives.csv",
        index=False
    )

    # ========================================================
    # CALIBRATION COMPARISON
    # ========================================================

    original = s[
        s["mode"] == "uncalibrated"
    ].drop(
        columns="mode"
    )

    calibrated = s[
        s["mode"] == "spatial"
    ].drop(
        columns="mode"
    )

    compare = original.merge(
        calibrated,
        on=[
            "selection",
            "model",
            "seed"
        ],
        suffixes=(
            "_original",
            "_spatial"
        ),
        validate="one_to_one"
    )

    for metric in (
        "avg_dice",
        "avg_iou",
        "avg_brier",
        "ece",
        "mce",
        "fg_ece",
        "fg_mce"
    ):

        original_column = (
            f"{metric}_original"
        )

        spatial_column = (
            f"{metric}_spatial"
        )

        if (
            original_column in compare.columns
            and spatial_column in compare.columns
        ):

            compare[
                f"delta_{metric}"
            ] = (
                compare[spatial_column]
                -
                compare[original_column]
            )

    compare.to_csv(
        OUT / "all_30_comparison.csv",
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    seed_all(42)

    print(
        "Evaluation only; NO segmentation training."
    )

    print("Device:", DEVICE)

    paths = [
        (
            selection,
            name,
            seed,
            MODELS_ROOT
            / selection
            / name
            / f"best_model_{seed}.pth"
        )

        for selection in SELECTIONS
        for name in MODELS
        for seed in SEEDS
    ]

    missing = [
        str(path)
        for _, _, _, path in paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing checkpoints:\n"
            +
            "\n".join(missing)
        )

    # Load original data and split.
    X, Y, labels = load_data()

    _, val_idx, test_idx = (
        load_original_split(labels)
    )

    dataset = SegmentationDataset(
        X,
        Y,
        transform=val_transform
    )

    val_loader = DataLoader(
        Subset(
            dataset,
            val_idx.tolist()
        ),
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        Subset(
            dataset,
            test_idx.tolist()
        ),
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    sample = next(
        iter(test_loader)
    )[0]

    if (
        sample.ndim != 4
        or sample.shape[1] != 1
    ):
        raise ValueError(
            f"Expected grayscale [B,1,H,W], "
            f"got {tuple(sample.shape)}"
        )

    summaries = []
    cases = []

    for n, (
        selection,
        name,
        seed,
        path
    ) in enumerate(paths, 1):

        print(
            f"\n[{n}/30] "
            f"{selection}/{name}/seed_{seed}"
        )

        seed_all(seed)

        model = load_model(path)

        folder = (
            OUT
            / selection
            / name
            / f"seed_{seed}"
        )

        # ====================================================
        # UNCALIBRATED EVALUATION
        # ====================================================

        raw_summary, raw_cases = evaluate(
            model,
            test_loader,
            selection,
            name,
            seed,
            "uncalibrated",
            folder / "uncalibrated",
            test_idx,
            labels
        )

        summaries.append(
            raw_summary
        )

        cases.append(
            raw_cases
        )

        # ====================================================
        # SPATIAL TEMPERATURE CALIBRATION
        # ====================================================

        temperature_path = (
            folder / "spatial_temperature.json"
        )

        if not temperature_path.is_file():

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

            print(
                "Fitting validation-only "
                "spatial temperatures."
            )

            stats = (
                fit_and_save_spatial_temperature(
                    model=model,
                    val_loader=val_loader,
                    device=DEVICE,
                    save_path=str(
                        temperature_path
                    ),
                    prob_threshold=0.5,
                    boundary_width=2,
                    max_iter=100
                )
            )

            (
                folder /
                "spatial_fit_stats.json"
            ).write_text(
                json.dumps(
                    stats,
                    indent=2
                )
            )

        scaler = (
            SpatialTemperatureScaler.load(
                str(temperature_path),
                device=DEVICE
            ).eval()
        )

        # ====================================================
        # CALIBRATED EVALUATION
        # ====================================================

        calibrated_summary, calibrated_cases = (
            evaluate(
                model,
                test_loader,
                selection,
                name,
                seed,
                "spatial",
                folder / "spatially_calibrated",
                test_idx,
                labels,
                scaler=scaler
            )
        )

        summaries.append(
            calibrated_summary
        )

        cases.append(
            calibrated_cases
        )

        # Save final reviewer tables after all 30 models.
        if n == len(paths):
            save_review_tables(
                summaries,
                cases
            )

        del model, scaler

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        "\nCompleted 30 checkpoints."
    )

    print(
        "Results saved to:",
        OUT
    )


if __name__ == "__main__":
    main()