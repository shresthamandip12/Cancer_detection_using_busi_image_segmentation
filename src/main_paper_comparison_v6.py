"""
main_paper_comparison_v3.py

Final IEEE-style paper comparison script.

This script compares every model under:
    1. Raw / non-calibrated prediction
    2. Global temperature scaling
    3. Spatial temperature scaling

For deterministic CNN models:
    - raw: sigmoid(model(images))
    - temperature: sigmoid(logits / T)
    - spatial: sigmoid(logits / T(x))

For BNN / MC-dropout models:
    - raw: average MC-dropout probabilities
    - temperature: scale logits for each MC pass, then average probabilities
    - spatial: spatial-scale logits for each MC pass, then average probabilities

Outputs:
    - full CSV result table
    - IEEE LaTeX table
    - ranking tables
    - combined IEEE dashboard figure
    - segmentation ranking figure
    - calibration comparison figure
    - calibration delta figure
    - per-case metrics and case panels

Place this file in src/ together with:
    segmentation_dataset.py
    transform.py
    image_upload.py
    evaluation_zero_shot_v2.py
    spatial_calibration.py
    temp_scaling.py
    cnn_with_no_boundary_loss.py
    cnn_standard_boundary_implementation.py
    cnn_plain_implementation.py
    bnn_plain_implementation.py

Run from src/:
    python main_paper_comparison_v3.py
"""

from __future__ import annotations

import importlib
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

import image_upload as iu
import segmentation_dataset as sd
from transform import val_transform

from evaluation_zero_shot_v6_all_curves import (
    evaluate_loader,
    predict_raw,
    save_paper_comparison_figures,
    save_combined_reliability_figures,
    save_combined_gt_vs_pred_confidence_curves,
)

from temp_scaling import TemperatureScaler
from spatial_calibration import SpatialTemperatureScaler


# =========================================================
# SETTINGS
# =========================================================
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 1
THRESHOLD = 0.5
POSTPROCESS_MIN_SIZE = 10
IMAGE_SIZE = 320

BASE_DIR = Path(__file__).resolve().parent
ASSET_PATH = BASE_DIR.parent / "assets"
MODEL_DIR = BASE_DIR / "saved_models"

OUT_DIR = BASE_DIR / "results_paper_final_comparison"
TEMP_SCALER_DIR = OUT_DIR / "temperature_scalers"
SPATIAL_SCALER_DIR = OUT_DIR / "spatial_scalers"

OUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_SCALER_DIR.mkdir(parents=True, exist_ok=True)
SPATIAL_SCALER_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# MODEL CONFIGS
# =========================================================
# Update checkpoint names if your saved_models folder uses different names.
MODEL_CONFIGS = [
    {
        "base_model": "CNN no boundary",
        "module_name": "cnn_with_no_boundary_loss",
        "checkpoint": MODEL_DIR / "plain_cnn_no_boundary_seed_42.pth",
        "predict_type": "deterministic",
    },
    {
        "base_model": "CNN standard boundary",
        "module_name": "cnn_standard_boundary_implementation",
        "checkpoint": MODEL_DIR / "plain_cnn_standard_boundary_seed_42.pth",
        "predict_type": "deterministic",
    },
    {
        "base_model": "Proposed Plain CNN + Entropy Boundary",
        "module_name": "cnn_plain_implementation",
        "checkpoint": MODEL_DIR / "plain_cnn_baseline_seed_42.pth",
        "predict_type": "deterministic",
    },
    {
        "base_model": "BNN proposed boundary",
        "module_name": "bnn_plain_implementation",
        "checkpoint": MODEL_DIR / "bnn_plain_entropy_boundary_seed_42.pth",
        "predict_type": "mc_dropout",
        "mc_passes": 10,
    },
]


# =========================================================
# REPRODUCIBILITY
# =========================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# DATA
# =========================================================
def load_busi_assets():
    X_benign, Y_benign = iu.store_data(str(ASSET_PATH / "benign"))
    X_malign, Y_malign = iu.store_data(str(ASSET_PATH / "malignant"))
    X_normal, Y_normal = iu.store_data(str(ASSET_PATH / "normal"))

    X = np.array(list(X_benign) + list(X_malign) + list(X_normal), dtype=object)
    Y = np.array(list(Y_benign) + list(Y_malign) + list(Y_normal), dtype=object)

    labels = np.concatenate(
        [
            np.zeros(len(X_benign)),
            np.ones(len(X_malign)),
            np.full(len(X_normal), 2),
        ]
    )

    return X, Y, labels


def make_val_test_loaders(X, Y, labels):
    indices = np.arange(len(X))

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=labels,
        random_state=SEED,
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=labels[temp_idx],
        random_state=SEED,
    )

    full_ds = sd.SegmentationDataset(X, Y, transform=val_transform)

    val_loader = DataLoader(
        Subset(full_ds, val_idx),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        Subset(full_ds, test_idx),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print(f"Split -> train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    return val_loader, test_loader


# =========================================================
# MODEL LOADING
# =========================================================
def load_model_from_config(cfg: Dict):
    module = importlib.import_module(cfg["module_name"])

    ckpt = Path(cfg["checkpoint"])
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found for {cfg['base_model']}: {ckpt}")

    model = module.build_model(device=DEVICE)
    model = module.load_model_weights(model, str(ckpt), DEVICE)
    model.eval()

    return model, module


# =========================================================
# DROPOUT CONTROL FOR BNN
# =========================================================
def enable_dropout_only(model: torch.nn.Module) -> None:
    """
    Enable dropout layers for MC-dropout inference while keeping BatchNorm in eval mode.
    """
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)):
            m.train()


# =========================================================
# CALIBRATED PREDICTION HELPERS
# =========================================================
def predict_with_temperature_scaler(model, images, scaler):
    model.eval()
    scaler.eval()

    with torch.no_grad():
        logits = model(images)
        return scaler.predict_proba_from_logits(logits).clamp(0.0, 1.0)


def predict_with_spatial_scaler(model, images, scaler):
    model.eval()
    scaler.eval()

    with torch.no_grad():
        logits = model(images)
        return scaler.predict_proba_from_logits(logits).clamp(0.0, 1.0)


def mc_predict_raw(model, images, module, mc_passes: int = 10):
    """
    Raw MC-dropout prediction for BNN.
    """
    if hasattr(module, "mc_dropout_predict"):
        return module.mc_dropout_predict(model, images, mc_passes=mc_passes)[0].clamp(0.0, 1.0)

    model.eval()
    enable_dropout_only(model)

    probs_list = []
    with torch.no_grad():
        for _ in range(mc_passes):
            logits = model(images)
            probs_list.append(torch.sigmoid(logits))

    return torch.stack(probs_list, dim=0).mean(dim=0).clamp(0.0, 1.0)


def mc_predict_with_temperature_scaler(model, images, scaler, mc_passes: int = 10):
    """
    BNN calibrated with global temperature scaling.
    Each stochastic logit map is scaled, converted to probability, and averaged.
    """
    model.eval()
    scaler.eval()
    enable_dropout_only(model)

    probs_list = []
    with torch.no_grad():
        for _ in range(mc_passes):
            logits = model(images)
            probs = scaler.predict_proba_from_logits(logits)
            probs_list.append(probs)

    return torch.stack(probs_list, dim=0).mean(dim=0).clamp(0.0, 1.0)


def mc_predict_with_spatial_scaler(model, images, scaler, mc_passes: int = 10):
    """
    BNN calibrated with spatial temperature scaling.
    Each stochastic logit map is spatially scaled, converted to probability, and averaged.
    """
    model.eval()
    scaler.eval()
    enable_dropout_only(model)

    probs_list = []
    with torch.no_grad():
        for _ in range(mc_passes):
            logits = model(images)
            probs = scaler.predict_proba_from_logits(logits)
            probs_list.append(probs)

    return torch.stack(probs_list, dim=0).mean(dim=0).clamp(0.0, 1.0)


def make_predict_fn(cfg: Dict, module, calibration: str = "raw", scaler=None):
    predict_type = cfg.get("predict_type", "deterministic")
    mc_passes = int(cfg.get("mc_passes", 10))

    if predict_type == "mc_dropout":
        if calibration == "temperature":
            return lambda model, images: mc_predict_with_temperature_scaler(
                model, images, scaler, mc_passes=mc_passes
            )

        if calibration == "spatial":
            return lambda model, images: mc_predict_with_spatial_scaler(
                model, images, scaler, mc_passes=mc_passes
            )

        return lambda model, images: mc_predict_raw(
            model, images, module, mc_passes=mc_passes
        )

    if calibration == "temperature":
        return lambda model, images: predict_with_temperature_scaler(model, images, scaler)

    if calibration == "spatial":
        return lambda model, images: predict_with_spatial_scaler(model, images, scaler)

    return lambda model, images: predict_raw(model, images)


# =========================================================
# FIT / LOAD CALIBRATORS
# =========================================================
def fit_or_load_temperature_scaler(model, cfg: Dict, val_loader):
    scaler_path = TEMP_SCALER_DIR / f"{cfg['module_name']}_global_temperature.json"

    if scaler_path.exists():
        print(f"Loading existing global temperature scaler: {scaler_path}")
        return TemperatureScaler.load(str(scaler_path), device=DEVICE)

    print(f"Fitting global temperature scaler for: {cfg['base_model']}")
    scaler = TemperatureScaler()
    stats = scaler.fit(model=model, val_loader=val_loader, device=DEVICE, max_iter=100)
    scaler.save(str(scaler_path))

    with open(TEMP_SCALER_DIR / f"{cfg['module_name']}_global_temperature_fit_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    return scaler


def fit_or_load_spatial_scaler(model, cfg: Dict, val_loader):
    scaler_path = SPATIAL_SCALER_DIR / f"{cfg['module_name']}_spatial_temperature.json"

    if scaler_path.exists():
        print(f"Loading existing spatial temperature scaler: {scaler_path}")
        return SpatialTemperatureScaler.load(str(scaler_path), device=DEVICE)

    print(f"Fitting spatial temperature scaler for: {cfg['base_model']}")
    scaler = SpatialTemperatureScaler(prob_threshold=THRESHOLD, boundary_width=2)
    stats = scaler.fit(model=model, val_loader=val_loader, device=DEVICE, max_iter=100)
    scaler.save(str(scaler_path))

    with open(SPATIAL_SCALER_DIR / f"{cfg['module_name']}_spatial_temperature_fit_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    return scaler


# =========================================================
# RUN ONE MODEL
# =========================================================
def evaluate_one(cfg: Dict, val_loader, test_loader) -> List[Dict]:
    model, module = load_model_from_config(cfg)
    rows = []

    # -------------------------
    # 1. Raw / non-calibrated
    # -------------------------
    raw_dir = OUT_DIR / cfg["module_name"] / "raw"
    raw_summary = evaluate_loader(
        model=model,
        loader=test_loader,
        device=DEVICE,
        predict_fn=make_predict_fn(cfg, module, calibration="raw"),
        threshold=THRESHOLD,
        min_size=POSTPROCESS_MIN_SIZE,
        save_dir=str(raw_dir),
        save_case_images=True,
        case_prefix=cfg["module_name"] + "_raw",
    )
    rows.append(flatten_summary(cfg, "raw", raw_summary, raw_dir))

    # -------------------------
    # 2. Global temperature scaling
    # -------------------------
    temp_scaler = fit_or_load_temperature_scaler(model, cfg, val_loader)
    temp_dir = OUT_DIR / cfg["module_name"] / "temperature_scaled"
    temp_summary = evaluate_loader(
        model=model,
        loader=test_loader,
        device=DEVICE,
        predict_fn=make_predict_fn(cfg, module, calibration="temperature", scaler=temp_scaler),
        threshold=THRESHOLD,
        min_size=POSTPROCESS_MIN_SIZE,
        save_dir=str(temp_dir),
        save_case_images=True,
        case_prefix=cfg["module_name"] + "_temperature",
    )
    rows.append(flatten_summary(cfg, "temperature", temp_summary, temp_dir))

    # -------------------------
    # 3. Spatial temperature scaling
    # -------------------------
    spatial_scaler = fit_or_load_spatial_scaler(model, cfg, val_loader)
    spatial_dir = OUT_DIR / cfg["module_name"] / "spatial_calibrated"
    spatial_summary = evaluate_loader(
        model=model,
        loader=test_loader,
        device=DEVICE,
        predict_fn=make_predict_fn(cfg, module, calibration="spatial", scaler=spatial_scaler),
        threshold=THRESHOLD,
        min_size=POSTPROCESS_MIN_SIZE,
        save_dir=str(spatial_dir),
        save_case_images=True,
        case_prefix=cfg["module_name"] + "_spatial",
    )
    rows.append(flatten_summary(cfg, "spatial", spatial_summary, spatial_dir))

    return rows


def flatten_summary(cfg: Dict, calibration: str, s: Dict, result_dir: Path) -> Dict:
    return {
        "model": f"{cfg['base_model']} ({calibration})",
        "base_model": cfg["base_model"],
        "module": cfg["module_name"],
        "calibration": calibration,
        "checkpoint": str(cfg["checkpoint"]),
        "result_dir": str(result_dir),
        "dice": s["avg_dice"],
        "std_dice": s["std_dice"],
        "iou": s["avg_iou"],
        "acc": s["avg_acc"],
        "brier": s["avg_brier"],
        "ece": s["ece"],
        "mce": s["mce"],
        "fg_ece": s["fg_ece"],
        "fg_mce": s["fg_mce"],
        "fg_prob_ece": s.get("fg_prob_ece", float("nan")),
        "fg_prob_mce": s.get("fg_prob_mce", float("nan")),
        "hd95": s["hd95"],
        "assd": s["assd"],
        "mask_error": s.get("mask_error", 1.0 - s["avg_dice"]),
        "area_abs_diff_pct": s.get("area_abs_diff_pct", float("nan")),
        "centroid_distance_px": s.get("centroid_distance_px", float("nan")),
        "centroid_distance_norm": s.get("centroid_distance_norm", float("nan")),
        "fp_pixels": s.get("fp_pixels", float("nan")),
        "fn_pixels": s.get("fn_pixels", float("nan")),
        "best_cases": s["best_cases"],
        "mild_cases": s["mild_cases"],
        "worst_cases": s["worst_cases"],
        "dice_zero_cases": s["dice_zero_cases"],
        "empty_cases": s["empty_cases"],
        "false_positive_empty_cases": s["false_positive_empty_cases"],
    }


# =========================================================
# TABLES / RANKING
# =========================================================
def save_tables_and_rankings(df: pd.DataFrame) -> None:
    df.to_csv(OUT_DIR / "paper_model_comparison_all_calibration_modes.csv", index=False)

    with open(OUT_DIR / "paper_model_comparison_all_calibration_modes.json", "w") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)

    with open(OUT_DIR / "paper_model_comparison_table.txt", "w") as f:
        f.write(df.to_string(index=False))

    # Full rankings across all versions.
    df.sort_values("dice", ascending=False).to_csv(OUT_DIR / "ranking_all_by_dice.csv", index=False)
    df.sort_values("ece", ascending=True).to_csv(OUT_DIR / "ranking_all_by_ece.csv", index=False)
    df.sort_values("fg_ece", ascending=True).to_csv(OUT_DIR / "ranking_all_by_fg_ece.csv", index=False)
    df.sort_values("brier", ascending=True).to_csv(OUT_DIR / "ranking_all_by_brier.csv", index=False)

    # Raw-only ranking for segmentation claim.
    raw = df[df["calibration"] == "raw"].copy()
    if len(raw) > 0:
        raw.sort_values(["dice", "iou"], ascending=False).to_csv(
            OUT_DIR / "ranking_raw_models_by_segmentation.csv",
            index=False,
        )

    # Calibration-only table.
    cal = df[df["calibration"] != "raw"].copy()
    if len(cal) > 0:
        cal.sort_values(["ece", "fg_ece", "brier"], ascending=True).to_csv(
            OUT_DIR / "ranking_calibrated_models_by_confidence.csv",
            index=False,
        )

    best = {
        "best_overall_dice": df.sort_values("dice", ascending=False).iloc[0].to_dict(),
        "best_overall_ece": df.sort_values("ece", ascending=True).iloc[0].to_dict(),
        "best_overall_fg_ece": df.sort_values("fg_ece", ascending=True).iloc[0].to_dict(),
    }

    if len(raw) > 0:
        best["best_raw_segmentation"] = raw.sort_values(["dice", "iou"], ascending=False).iloc[0].to_dict()

    with open(OUT_DIR / "best_model_summary.json", "w") as f:
        json.dump(best, f, indent=2)


def save_ieee_latex_table(df: pd.DataFrame) -> None:
    """
    Save IEEE-style LaTeX table for Overleaf.

    Output:
        results_paper_final_comparison/ieee_model_comparison_table.tex

    In Overleaf:
        \\input{ieee_model_comparison_table.tex}
    """
    cols = [
        "base_model",
        "calibration",
        "dice",
        "iou",
        "acc",
        "brier",
        "ece",
        "fg_ece",
        "hd95",
        "assd",
        "best_cases",
        "mild_cases",
        "worst_cases",
    ]

    table_df = df[cols].copy()

    table_df["calibration"] = table_df["calibration"].replace(
        {
            "raw": "Raw",
            "temperature": "Temp.",
            "spatial": "Spatial",
        }
    )

    table_df = table_df.rename(
        columns={
            "base_model": "Model",
            "calibration": "Calib.",
            "dice": "Dice",
            "iou": "IoU",
            "acc": "Acc.",
            "brier": "Brier",
            "ece": "ECE",
            "fg_ece": "FG-ECE",
            "hd95": "HD95",
            "assd": "ASSD",
            "best_cases": "Best",
            "mild_cases": "Mild",
            "worst_cases": "Worst",
        }
    )

    numeric_cols = ["Dice", "IoU", "Acc.", "Brier", "ECE", "FG-ECE", "HD95", "ASSD"]
    for col in numeric_cols:
        table_df[col] = table_df[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "-")

    count_cols = ["Best", "Mild", "Worst"]
    for col in count_cols:
        table_df[col] = table_df[col].apply(lambda x: f"{int(x)}" if pd.notna(x) else "-")

    latex = table_df.to_latex(
        index=False,
        escape=False,
        column_format="llccccccccccc",
        caption=(
            "Quantitative comparison of segmentation and calibration performance "
            "across CNN and BNN models under raw, global temperature scaling, "
            "and spatial temperature scaling settings."
        ),
        label="tab:model_comparison_all",
    )

    # Wrap in table* for IEEE two-column paper.
    latex_wrapped = (
        "\\begin{table*}[!t]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        "\\renewcommand{\\arraystretch}{1.15}\n"
        + latex.replace("\\begin{table}", "").replace("\\end{table}", "")
        + "\\end{table*}\n"
    )

    out_path = OUT_DIR / "ieee_model_comparison_table.tex"
    out_path.write_text(latex_wrapped)
    print(f"Saved IEEE LaTeX table: {out_path}")


# =========================================================
# PAPER CLAIM SUMMARY
# =========================================================
def write_paper_claim_summary(df: pd.DataFrame, out_dir: Path, highlight_model: str) -> None:
    raw = df[df["calibration"] == "raw"].copy()
    temp = df[df["calibration"] == "temperature"].copy()
    spatial = df[df["calibration"] == "spatial"].copy()

    lines = []
    lines.append("PAPER RESULT CLAIM SUMMARY")
    lines.append("=" * 90)
    lines.append("")
    lines.append("Claim 1: Best segmentation model should be selected using RAW/NON-CALIBRATED Dice and IoU.")

    if len(raw) > 0:
        raw_rank = raw.sort_values(["dice", "iou"], ascending=False).reset_index(drop=True)
        best_raw = raw_rank.iloc[0]
        lines.append(
            f"Best raw segmentation model: {best_raw['base_model']} "
            f"(Dice={best_raw['dice']:.4f}, IoU={best_raw['iou']:.4f}, "
            f"Accuracy={best_raw['acc']:.4f})."
        )

        highlight_rows = raw[raw["base_model"] == highlight_model]
        if len(highlight_rows) > 0:
            h = highlight_rows.iloc[0]
            rank = int(raw_rank.index[raw_rank["base_model"].values == highlight_model][0]) + 1
            lines.append(
                f"Highlighted proposed model raw rank: {rank}/{len(raw_rank)} "
                f"(Dice={h['dice']:.4f}, IoU={h['iou']:.4f}, Accuracy={h['acc']:.4f})."
            )

    lines.append("")
    lines.append("Claim 2: Calibration should be interpreted through confidence metrics, not mask-shape improvement.")
    lines.append("The key calibration metrics are ECE, FG-ECE, and Brier score.")

    for base in df["base_model"].unique():
        r = raw[raw["base_model"] == base]
        t = temp[temp["base_model"] == base]
        s = spatial[spatial["base_model"] == base]

        if len(r) == 0:
            continue

        r = r.iloc[0]
        lines.append("")
        lines.append(f"Model: {base}")
        lines.append(
            f"  Raw: Dice={r['dice']:.4f}, IoU={r['iou']:.4f}, "
            f"ECE={r['ece']:.4f}, FG-ECE={r['fg_ece']:.4f}, Brier={r['brier']:.4f}"
        )

        if len(t) > 0:
            t = t.iloc[0]
            lines.append(
                f"  Temperature: ECE={t['ece']:.4f} "
                f"(delta={t['ece'] - r['ece']:+.4f}), "
                f"FG-ECE={t['fg_ece']:.4f} "
                f"(delta={t['fg_ece'] - r['fg_ece']:+.4f}), "
                f"Brier={t['brier']:.4f} "
                f"(delta={t['brier'] - r['brier']:+.4f}), "
                f"Dice={t['dice']:.4f} "
                f"(delta={t['dice'] - r['dice']:+.4f})"
            )

        if len(s) > 0:
            s = s.iloc[0]
            lines.append(
                f"  Spatial: ECE={s['ece']:.4f} "
                f"(delta={s['ece'] - r['ece']:+.4f}), "
                f"FG-ECE={s['fg_ece']:.4f} "
                f"(delta={s['fg_ece'] - r['fg_ece']:+.4f}), "
                f"Brier={s['brier']:.4f} "
                f"(delta={s['brier'] - r['brier']:+.4f}), "
                f"Dice={s['dice']:.4f} "
                f"(delta={s['dice'] - r['dice']:+.4f})"
            )

    lines.append("")
    lines.append("Recommended paper interpretation:")
    lines.append(
        "Use raw/non-calibrated Dice and IoU to support the segmentation-performance claim. "
        "Use global temperature scaling as the standard calibration baseline. "
        "Use spatial temperature scaling as the spatially structured calibration method. "
        "Report whether calibration improves ECE, FG-ECE, and Brier score. "
        "Do not claim calibration improves segmentation masks unless Dice/IoU also improve."
    )

    out_path = out_dir / "paper_claim_summary.txt"
    out_path.write_text("\n".join(lines))
    print(f"Saved paper claim summary: {out_path}")


# =========================================================
# MAIN
# =========================================================
def main() -> None:
    set_seed(SEED)

    print("=" * 100)
    print("FINAL PAPER COMPARISON: RAW VS GLOBAL TEMP VS SPATIAL TEMP FOR CNN AND BNN")
    print(f"Device : {DEVICE}")
    print(f"Assets : {ASSET_PATH}")
    print(f"Output : {OUT_DIR}")
    print("=" * 100)

    X, Y, labels = load_busi_assets()
    val_loader, test_loader = make_val_test_loaders(X, Y, labels)

    all_rows = []

    for cfg in MODEL_CONFIGS:
        print("\n" + "=" * 100)
        print(f"Evaluating: {cfg['base_model']}")
        print("=" * 100)

        rows = evaluate_one(cfg, val_loader, test_loader)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)

    save_tables_and_rankings(df)
    save_ieee_latex_table(df)
    save_paper_comparison_figures(
        df,
        str(OUT_DIR / "paper_figures"),
        highlight_model="Proposed Plain CNN + Entropy Boundary",
    )
    write_paper_claim_summary(
        df,
        OUT_DIR,
        highlight_model="Proposed Plain CNN + Entropy Boundary",
    )

    # Combined all-model confidence/reliability plots for the paper.
    # These create the GT-vs-predicted confidence curves together instead of one file per model.
    for mode in ["raw", "temperature", "spatial"]:
        save_combined_reliability_figures(
            df,
            str(OUT_DIR / "paper_figures"),
            calibration_mode=mode,
        )
        save_combined_gt_vs_pred_confidence_curves(
            df,
            str(OUT_DIR / "paper_figures"),
            calibration_mode=mode,
        )

    print("\n========== FINAL COMPARISON TABLE ==========")
    print(
        df[
            [
                "model",
                "dice",
                "iou",
                "acc",
                "brier",
                "ece",
                "fg_ece",
                "mask_error",
                "area_abs_diff_pct",
                "centroid_distance_px",
                "best_cases",
                "mild_cases",
                "worst_cases",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved all outputs to: {OUT_DIR}")
    print("Main paper dashboard figure:", OUT_DIR / "paper_figures" / "IEEE_single_dashboard_all_results.png")
    print("IEEE LaTeX table:", OUT_DIR / "ieee_model_comparison_table.tex")


if __name__ == "__main__":
    main()
