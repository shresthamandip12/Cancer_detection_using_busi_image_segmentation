"""
evaluation_zero_shot.py

Paper-ready evaluation utilities for breast ultrasound lesion segmentation.
Use this file for both in-distribution test evaluation and external zero-shot
validation. It computes segmentation, calibration, reliability, failure-case,
and paper-figure outputs.

Place this file inside your src/ directory.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

EPS = 1e-8


# =========================================================
# BASIC METRICS
# =========================================================
def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()


def binarize_probs(probs: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (probs >= threshold).float()


def remove_small_components(mask_np: np.ndarray, min_size: int = 10) -> np.ndarray:
    """Remove tiny binary components using scipy if available, otherwise return mask."""
    if min_size <= 0:
        return mask_np.astype(np.uint8)
    try:
        from scipy import ndimage as ndi
    except Exception:
        return mask_np.astype(np.uint8)

    labeled, n = ndi.label(mask_np.astype(bool))
    if n == 0:
        return mask_np.astype(np.uint8)
    sizes = ndi.sum(mask_np.astype(bool), labeled, index=np.arange(1, n + 1))
    keep = np.zeros_like(mask_np, dtype=bool)
    for i, s in enumerate(sizes, start=1):
        if s >= min_size:
            keep |= labeled == i
    return keep.astype(np.uint8)


def dice_iou_acc(pred_bin: np.ndarray, target_bin: np.ndarray) -> Tuple[float, float, float]:
    pred = pred_bin.astype(bool)
    target = target_bin.astype(bool)
    inter = np.logical_and(pred, target).sum()
    pred_sum = pred.sum()
    target_sum = target.sum()
    union = np.logical_or(pred, target).sum()
    dice = (2.0 * inter + EPS) / (pred_sum + target_sum + EPS)
    iou = (inter + EPS) / (union + EPS)
    acc = (pred == target).mean()
    return float(dice), float(iou), float(acc)


def brier_score(probs_np: np.ndarray, target_np: np.ndarray) -> float:
    return float(np.mean((probs_np.astype(np.float64) - target_np.astype(np.float64)) ** 2))


def expected_calibration_error(
    probs_np: np.ndarray,
    target_np: np.ndarray,
    n_bins: int = 15,
    foreground_only: bool = False,
) -> Tuple[float, float, pd.DataFrame]:
    """
    Binary segmentation ECE using pixel confidence.
    confidence = max(p, 1-p), correctness = predicted_label == true_label.
    For foreground_only=True, compute over pixels where target==1.
    """
    p = probs_np.reshape(-1).astype(np.float64)
    y = target_np.reshape(-1).astype(np.float64)

    if foreground_only:
        keep = y > 0.5
        p = p[keep]
        y = y[keep]

    if p.size == 0:
        cols = ["bin", "bin_low", "bin_high", "count", "confidence", "accuracy", "gap"]
        return float("nan"), float("nan"), pd.DataFrame(columns=cols)

    pred = (p >= 0.5).astype(np.float64)
    conf = np.maximum(p, 1.0 - p)
    corr = (pred == y).astype(np.float64)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    mce = 0.0
    total = len(conf)

    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        if i == n_bins - 1:
            idx = (conf >= low) & (conf <= high)
        else:
            idx = (conf >= low) & (conf < high)
        count = int(idx.sum())
        if count == 0:
            avg_conf = np.nan
            avg_acc = np.nan
            gap = np.nan
        else:
            avg_conf = float(conf[idx].mean())
            avg_acc = float(corr[idx].mean())
            gap = abs(avg_acc - avg_conf)
            ece += (count / total) * gap
            mce = max(mce, gap)
        rows.append({
            "bin": i + 1,
            "bin_low": low,
            "bin_high": high,
            "count": count,
            "confidence": avg_conf,
            "accuracy": avg_acc,
            "gap": gap,
        })

    return float(ece), float(mce), pd.DataFrame(rows)


def foreground_probability_calibration(
    probs_np: np.ndarray,
    target_np: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, float, pd.DataFrame]:
    """
    Lesion-pixel reliability over the full probability range [0, 1].

    This is different from standard ECE above. Standard binary ECE uses
    confidence=max(p,1-p), so the x-axis starts at 0.5. For the paper, this
    function is easier to understand because it compares:
        x = predicted foreground probability p
        y = observed foreground frequency/accuracy in that bin

    For segmentation, this is useful because it directly asks:
    when the model says lesion probability is 0.7, how often is that pixel
    actually lesion?
    """
    p = probs_np.reshape(-1).astype(np.float64)
    y = target_np.reshape(-1).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    mce = 0.0
    total = len(p)

    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        if i == n_bins - 1:
            idx = (p >= low) & (p <= high)
        else:
            idx = (p >= low) & (p < high)
        count = int(idx.sum())
        if count == 0:
            avg_prob = np.nan
            observed_fg = np.nan
            gap = np.nan
        else:
            avg_prob = float(p[idx].mean())
            observed_fg = float(y[idx].mean())
            gap = abs(observed_fg - avg_prob)
            ece += (count / total) * gap
            mce = max(mce, gap)
        rows.append({
            "bin": i + 1,
            "bin_low": low,
            "bin_high": high,
            "count": count,
            "confidence": avg_prob,
            "accuracy": observed_fg,
            "gap": gap,
        })

    return float(ece), float(mce), pd.DataFrame(rows)


def boundary_metrics(pred_bin: np.ndarray, target_bin: np.ndarray) -> Tuple[float, float]:
    """
    HD95 and ASSD. Returns NaN if scipy is unavailable or if either mask is empty.
    """
    try:
        from scipy import ndimage as ndi
        from scipy.spatial.distance import cdist
    except Exception:
        return float("nan"), float("nan")

    pred = pred_bin.astype(bool)
    target = target_bin.astype(bool)
    if pred.sum() == 0 or target.sum() == 0:
        return float("nan"), float("nan")

    def surface(mask: np.ndarray) -> np.ndarray:
        eroded = ndi.binary_erosion(mask)
        return np.logical_xor(mask, eroded)

    ps = np.argwhere(surface(pred))
    ts = np.argwhere(surface(target))
    if len(ps) == 0 or len(ts) == 0:
        return float("nan"), float("nan")

    d1 = cdist(ps, ts).min(axis=1)
    d2 = cdist(ts, ps).min(axis=1)
    all_d = np.concatenate([d1, d2])
    return float(np.percentile(all_d, 95)), float(all_d.mean())


# =========================================================
# PREDICTION WRAPPERS
# =========================================================
def predict_raw(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        logits = model(images)
        return torch.sigmoid(logits)


def predict_with_spatial_scaler(model: torch.nn.Module, images: torch.Tensor, scaler) -> torch.Tensor:
    model.eval()
    scaler.eval()
    with torch.no_grad():
        logits = model(images)
        return scaler.predict_proba_from_logits(logits)


def predictive_entropy(probs: torch.Tensor) -> torch.Tensor:
    return -(probs * torch.log(probs + EPS) + (1.0 - probs) * torch.log(1.0 - probs + EPS))



def mask_geometry_errors(pred_bin: np.ndarray, target_bin: np.ndarray) -> Dict[str, float]:
    """
    Paper-friendly mask-to-ground-truth difference metrics.

    Returns:
        mask_error: 1 - Dice, so 0 is perfect and larger is worse.
        area_abs_diff_pct: absolute predicted-vs-GT area error in percent.
        area_signed_diff_pct: positive means over-segmentation, negative means under-segmentation.
        centroid_distance_px: Euclidean distance between predicted and GT mask centers in pixels.
        centroid_distance_norm: centroid distance normalized by image diagonal.
        fp_pixels/fn_pixels: false-positive and false-negative pixel counts.
    """
    pred = pred_bin.astype(bool)
    target = target_bin.astype(bool)
    h, w = target.shape[-2], target.shape[-1]
    diag = float(np.sqrt(h * h + w * w) + EPS)

    dice, _, _ = dice_iou_acc(pred.astype(np.uint8), target.astype(np.uint8))
    pred_area = float(pred.sum())
    gt_area = float(target.sum())

    fp = int(np.logical_and(pred, ~target).sum())
    fn = int(np.logical_and(~pred, target).sum())

    if gt_area > 0:
        area_signed = 100.0 * (pred_area - gt_area) / (gt_area + EPS)
        area_abs = abs(area_signed)
    elif pred_area == 0:
        area_signed = 0.0
        area_abs = 0.0
    else:
        area_signed = float("inf")
        area_abs = float("inf")

    if pred_area > 0 and gt_area > 0:
        py, px = np.argwhere(pred).mean(axis=0)
        ty, tx = np.argwhere(target).mean(axis=0)
        centroid_px = float(np.sqrt((py - ty) ** 2 + (px - tx) ** 2))
        centroid_norm = centroid_px / diag
    else:
        centroid_px = float("nan")
        centroid_norm = float("nan")

    return {
        "mask_error": float(1.0 - dice),
        "area_abs_diff_pct": float(area_abs),
        "area_signed_diff_pct": float(area_signed),
        "centroid_distance_px": float(centroid_px),
        "centroid_distance_norm": float(centroid_norm),
        "fp_pixels": fp,
        "fn_pixels": fn,
    }

# =========================================================
# CASE FIGURES
# =========================================================
def save_case_panel(
    image: np.ndarray,
    target: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    out_path: str,
    title: str,
) -> None:
    entropy = -(prob * np.log(prob + EPS) + (1 - prob) * np.log(1 - prob + EPS))
    fig, axes = plt.subplots(1, 5, figsize=(13, 3))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input")
    axes[1].imshow(target, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("GT")
    axes[2].imshow(prob, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Probability")
    axes[3].imshow(pred, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Prediction")
    axes[4].imshow(entropy, cmap="gray")
    axes[4].set_title("Entropy")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# EVALUATION CORE
# =========================================================
def evaluate_loader(
    model: torch.nn.Module,
    loader,
    device: str,
    predict_fn: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor] = predict_raw,
    threshold: float = 0.5,
    min_size: int = 10,
    save_dir: str = "results_eval",
    save_case_images: bool = True,
    case_prefix: str = "case",
) -> Dict[str, float]:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    cases_dir = Path(save_dir) / "case_panels"
    if save_case_images:
        cases_dir.mkdir(parents=True, exist_ok=True)

    all_probs, all_targets = [], []
    rows = []

    model.eval()
    global_case_id = 0
    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device, dtype=torch.float32)
        masks = masks.to(device, dtype=torch.float32)
        probs = predict_fn(model, images).detach().clamp(0, 1)

        for b in range(images.size(0)):
            prob_np = _to_numpy(probs[b, 0])
            tgt_np = _to_numpy(masks[b, 0])
            pred_np = (prob_np >= threshold).astype(np.uint8)
            pred_np = remove_small_components(pred_np, min_size=min_size)
            tgt_bin = (tgt_np > 0.5).astype(np.uint8)

            dice, iou, acc = dice_iou_acc(pred_np, tgt_bin)
            brier = brier_score(prob_np, tgt_bin)
            hd95, assd = boundary_metrics(pred_np, tgt_bin)
            geom = mask_geometry_errors(pred_np, tgt_bin)
            empty_case = int(tgt_bin.sum() == 0)
            fp_empty = int(empty_case and pred_np.sum() > 0)

            # Fixed paper-wide case grouping rule. Keep this SAME everywhere.
            if dice >= 0.70:
                group = "best"
            elif dice >= 0.30:
                group = "mild"
            else:
                group = "worst"

            rows.append({
                "case_id": global_case_id,
                "dice": dice,
                "iou": iou,
                "accuracy": acc,
                "brier": brier,
                "hd95": hd95,
                "assd": assd,
                "mask_error": geom["mask_error"],
                "area_abs_diff_pct": geom["area_abs_diff_pct"],
                "area_signed_diff_pct": geom["area_signed_diff_pct"],
                "centroid_distance_px": geom["centroid_distance_px"],
                "centroid_distance_norm": geom["centroid_distance_norm"],
                "fp_pixels": geom["fp_pixels"],
                "fn_pixels": geom["fn_pixels"],
                "gt_area": int(tgt_bin.sum()),
                "pred_area": int(pred_np.sum()),
                "empty_case": empty_case,
                "false_positive_empty": fp_empty,
                "group": group,
            })

            all_probs.append(prob_np.reshape(-1))
            all_targets.append(tgt_bin.reshape(-1))

            if save_case_images and (global_case_id < 8 or group == "worst"):
                img_np = _to_numpy(images[b, 0])
                # undo Normalize(mean=.5,std=.5) approximately for display
                img_np = np.clip(img_np * 0.5 + 0.5, 0, 1)
                save_case_panel(
                    image=img_np,
                    target=tgt_bin,
                    prob=prob_np,
                    pred=pred_np,
                    out_path=str(cases_dir / f"{case_prefix}_{global_case_id:04d}_{group}.png"),
                    title=f"{case_prefix} {global_case_id} | Dice={dice:.3f} | {group}",
                )
            global_case_id += 1

    case_df = pd.DataFrame(rows)
    case_df.to_csv(Path(save_dir) / "per_case_metrics.csv", index=False)

    probs_all = np.concatenate(all_probs)
    targets_all = np.concatenate(all_targets)
    ece, mce, rel_df = expected_calibration_error(probs_all, targets_all, n_bins=15)
    fg_ece, fg_mce, fg_rel_df = expected_calibration_error(probs_all, targets_all, n_bins=15, foreground_only=True)

    # Extra foreground-probability reliability curve.
    # This uses probability p directly over [0, 1] for lesion pixels only.
    # It fixes the old issue where foreground plots started only at 0.5 because
    # confidence=max(p,1-p) was used.
    fg_prob_ece, fg_prob_mce, fg_prob_rel_df = foreground_probability_calibration(
        probs_all, targets_all, n_bins=10
    )

    rel_df.to_csv(Path(save_dir) / "reliability_bins.csv", index=False)
    fg_rel_df.to_csv(Path(save_dir) / "foreground_reliability_bins.csv", index=False)
    fg_prob_rel_df.to_csv(Path(save_dir) / "fullrange_foreground_probability_bins.csv", index=False)

    summary = {
        "num_cases": int(len(case_df)),
        "avg_dice": float(case_df["dice"].mean()),
        "std_dice": float(case_df["dice"].std(ddof=0)),
        "avg_iou": float(case_df["iou"].mean()),
        "avg_acc": float(case_df["accuracy"].mean()),
        "avg_brier": float(case_df["brier"].mean()),
        "ece": float(ece),
        "mce": float(mce),
        "fg_ece": float(fg_ece),
        "fg_mce": float(fg_mce),
        "fg_prob_ece": float(fg_prob_ece),
        "fg_prob_mce": float(fg_prob_mce),
        "hd95": float(case_df["hd95"].mean(skipna=True)),
        "assd": float(case_df["assd"].mean(skipna=True)),
        "mask_error": float(case_df["mask_error"].mean(skipna=True)),
        "area_abs_diff_pct": float(case_df["area_abs_diff_pct"].replace([np.inf, -np.inf], np.nan).mean(skipna=True)),
        "centroid_distance_px": float(case_df["centroid_distance_px"].mean(skipna=True)),
        "centroid_distance_norm": float(case_df["centroid_distance_norm"].mean(skipna=True)),
        "fp_pixels": float(case_df["fp_pixels"].mean(skipna=True)),
        "fn_pixels": float(case_df["fn_pixels"].mean(skipna=True)),
        "best_cases": int((case_df["group"] == "best").sum()),
        "mild_cases": int((case_df["group"] == "mild").sum()),
        "worst_cases": int((case_df["group"] == "worst").sum()),
        "dice_zero_cases": int((case_df["dice"] <= 1e-6).sum()),
        "empty_cases": int(case_df["empty_case"].sum()),
        "false_positive_empty_cases": int(case_df["false_positive_empty"].sum()),
    }
    with open(Path(save_dir) / "overall_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_reliability(rel_df, str(Path(save_dir) / "reliability_diagram.png"), title="Reliability Diagram")
    plot_reliability(fg_rel_df, str(Path(save_dir) / "foreground_reliability_diagram.png"), title="Foreground Reliability Diagram")
    plot_foreground_probability_reliability(
        fg_prob_rel_df,
        str(Path(save_dir) / "fullrange_foreground_probability_reliability.png"),
        title="Full-Range Foreground Probability Reliability"
    )
    plot_case_distribution(case_df, str(Path(save_dir) / "case_quality_distribution.png"))

    return summary


# =========================================================
# PLOTS FOR SINGLE MODEL
# =========================================================
def plot_reliability(rel_df: pd.DataFrame, out_path: str, title: str = "Reliability Diagram") -> None:
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    valid = rel_df.dropna(subset=["confidence", "accuracy"])
    if len(valid) > 0:
        ax.plot(valid["confidence"], valid["accuracy"], marker="o", linewidth=1.5, label="Model")
    ax.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", linewidth=1.2, label="Perfect")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_case_distribution(case_df: pd.DataFrame, out_path: str) -> None:
    counts = case_df["group"].value_counts().reindex(["best", "mild", "worst"]).fillna(0)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    bars = ax.bar(counts.index, counts.values)
    ax.bar_label(bars, fmt="%.0f", padding=2)
    ax.set_ylabel("Number of cases")
    ax.set_title("Case Quality Distribution")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# PLOTS FOR MULTI-MODEL PAPER COMPARISON
# =========================================================
def save_paper_comparison_figures(df: pd.DataFrame, out_dir: str, highlight_model: str = None) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df = df.copy()

    # 1. Single dashboard figure requested by user.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    _grouped_bar(ax, df, ["dice", "iou", "acc"], "Segmentation Metrics", ylabel="Score")
    ax = axes[0, 1]
    _grouped_bar(ax, df, ["brier", "ece", "fg_ece"], "Calibration Metrics", ylabel="Lower is better")
    ax = axes[1, 0]
    _grouped_bar(ax, df, ["best_cases", "mild_cases", "worst_cases"], "Case Groups", ylabel="Count")
    ax = axes[1, 1]
    plot_normalized_score_on_axis(ax, df)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "IEEE_single_dashboard_all_results.png", dpi=600, bbox_inches="tight")
    fig.savefig(Path(out_dir) / "IEEE_single_dashboard_all_results.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. Individual figures are usually better for IEEE paper layout.
    for metrics, name, ylabel in [
        (["dice", "iou", "acc"], "fig_segmentation_metrics", "Score"),
        (["brier", "ece", "fg_ece"], "fig_calibration_metrics", "Lower is better"),
        (["best_cases", "mild_cases", "worst_cases"], "fig_case_groups", "Count"),
    ]:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        _grouped_bar(ax, df, metrics, name.replace("fig_", "").replace("_", " ").title(), ylabel=ylabel)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / f"{name}.png", dpi=600, bbox_inches="tight")
        fig.savefig(Path(out_dir) / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    plot_normalized_score_on_axis(ax, df)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "fig_normalized_overall_score.png", dpi=600, bbox_inches="tight")
    fig.savefig(Path(out_dir) / "fig_normalized_overall_score.pdf", bbox_inches="tight")
    plt.close(fig)

    # 3. Raw-vs-calibrated delta plot if both versions exist.
    if "calibration" in df.columns:
        save_raw_vs_calibrated_delta(df, out_dir)
        save_ieee_claim_figures(df, out_dir, highlight_model=highlight_model)


def _grouped_bar(ax, df: pd.DataFrame, metrics: List[str], title: str, ylabel: str) -> None:
    metrics = [m for m in metrics if m in df.columns]
    labels = df["model"].astype(str).tolist()
    x = np.arange(len(labels))
    width = 0.8 / max(len(metrics), 1)
    for i, metric in enumerate(metrics):
        vals = df[metric].astype(float).values
        offsets = x - 0.4 + width / 2 + i * width
        bars = ax.bar(offsets, vals, width, label=metric)
        for bar, val in zip(bars, vals):
            if np.isfinite(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{val:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False, fontsize=8)


def plot_normalized_score_on_axis(ax, df: pd.DataFrame) -> None:
    metric_info = {
        "dice": True, "iou": True, "acc": True,
        "brier": False, "ece": False, "fg_ece": False,
        "hd95": False, "assd": False,
    }
    scores = []
    for _, row in df.iterrows():
        vals = []
        for metric, higher_better in metric_info.items():
            if metric not in df.columns or df[metric].isna().all():
                continue
            col = df[metric].astype(float)
            v = float(row[metric])
            if not np.isfinite(v):
                continue
            mn, mx = float(np.nanmin(col)), float(np.nanmax(col))
            norm = 1.0 if abs(mx - mn) < 1e-12 else (v - mn) / (mx - mn)
            if not higher_better:
                norm = 1.0 - norm
            vals.append(norm)
        scores.append(np.mean(vals) if vals else np.nan)
    bars = ax.bar(df["model"].astype(str), scores)
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Normalized score")
    ax.set_title("Overall Normalized Performance")
    ax.set_xticklabels(df["model"].astype(str), rotation=20, ha="right", fontsize=8)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)


def save_raw_vs_calibrated_delta(df: pd.DataFrame, out_dir: str) -> None:
    raw = df[df["calibration"].astype(str).str.lower() == "raw"]
    cal = df[df["calibration"].astype(str).str.lower() != "raw"]
    rows = []
    for base_name in raw["base_model"].unique():
        r = raw[raw["base_model"] == base_name].iloc[0]
        cands = cal[cal["base_model"] == base_name]
        for _, c in cands.iterrows():
            rows.append({
                "model": base_name,
                "calibration": c["calibration"],
                "delta_dice": c["dice"] - r["dice"],
                "delta_iou": c["iou"] - r["iou"],
                "delta_brier": c["brier"] - r["brier"],
                "delta_ece": c["ece"] - r["ece"],
                "delta_fg_ece": c["fg_ece"] - r["fg_ece"],
            })
    if not rows:
        return
    delta_df = pd.DataFrame(rows)
    delta_df.to_csv(Path(out_dir) / "raw_vs_calibrated_delta.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    show = delta_df.copy()
    show["label"] = show["model"] + " + " + show["calibration"]
    x = np.arange(len(show))
    width = 0.25
    for i, metric in enumerate(["delta_dice", "delta_ece", "delta_fg_ece"]):
        ax.bar(x + (i - 1) * width, show[metric], width, label=metric)
    ax.axhline(0, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(show["label"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Delta vs raw")
    ax.set_title("Effect of Calibration")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "fig_calibration_delta.png", dpi=600, bbox_inches="tight")
    fig.savefig(Path(out_dir) / "fig_calibration_delta.pdf", bbox_inches="tight")
    plt.close(fig)


# =========================================================
# IEEE CLAIM-SPECIFIC FIGURES
# =========================================================
def save_ieee_claim_figures(df: pd.DataFrame, out_dir: str, highlight_model: str = None) -> None:
    """
    Saves paper-specific figures that keep the claims separate:
    1) raw/non-calibrated segmentation comparison;
    2) raw-vs-calibrated confidence improvement;
    3) single combined paper summary dashboard.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw = df[df["calibration"].astype(str).str.lower() == "raw"].copy()
    cal = df[df["calibration"].astype(str).str.lower() != "raw"].copy()

    # -----------------------------------------------------
    # Figure A: Raw/non-calibrated segmentation ranking
    # This supports the claim: proposed/plain CNN is best for segmentation.
    # -----------------------------------------------------
    if len(raw) > 0:
        raw = raw.sort_values("dice", ascending=False).reset_index(drop=True)
        labels = raw["base_model"].astype(str).tolist()
        x = np.arange(len(raw))
        width = 0.25

        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        bars1 = ax.bar(x - width, raw["dice"].astype(float), width, label="Dice")
        bars2 = ax.bar(x, raw["iou"].astype(float), width, label="IoU")
        bars3 = ax.bar(x + width, raw["acc"].astype(float), width, label="Accuracy")

        ax.set_title("Non-Calibrated Segmentation Performance")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        ax.legend(frameon=False, fontsize=8)

        # Mark highlighted/proposed model if requested
        if highlight_model is not None:
            for i, name in enumerate(labels):
                if name == highlight_model:
                    ax.text(i, 1.02, "Best proposed model", ha="center", va="bottom", fontsize=8, fontweight="bold")

        for bars in [bars1, bars2, bars3]:
            for b in bars:
                val = b.get_height()
                if np.isfinite(val):
                    ax.text(b.get_x() + b.get_width()/2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=6, rotation=90)

        fig.tight_layout()
        fig.savefig(out / "fig_A_raw_non_calibrated_segmentation_ranking.png", dpi=600, bbox_inches="tight")
        fig.savefig(out / "fig_A_raw_non_calibrated_segmentation_ranking.pdf", bbox_inches="tight")
        plt.close(fig)

    # -----------------------------------------------------
    # Figure B: Calibration confidence improvement
    # This supports the claim: calibration improves confidence/reliability.
    # Lower ECE/Brier is better.
    # -----------------------------------------------------
    rows = []
    if len(raw) > 0 and len(cal) > 0:
        for base in raw["base_model"].unique():
            r = raw[raw["base_model"] == base]
            c = cal[cal["base_model"] == base]
            if len(r) == 0 or len(c) == 0:
                continue
            r = r.iloc[0]
            c = c.iloc[0]
            rows.append({
                "base_model": base,
                "raw_ece": float(r["ece"]),
                "cal_ece": float(c["ece"]),
                "raw_fg_ece": float(r["fg_ece"]),
                "cal_fg_ece": float(c["fg_ece"]),
                "raw_brier": float(r["brier"]),
                "cal_brier": float(c["brier"]),
                "raw_dice": float(r["dice"]),
                "cal_dice": float(c["dice"]),
                "delta_ece": float(c["ece"] - r["ece"]),
                "delta_fg_ece": float(c["fg_ece"] - r["fg_ece"]),
                "delta_brier": float(c["brier"] - r["brier"]),
                "delta_dice": float(c["dice"] - r["dice"]),
            })

    if rows:
        comp = pd.DataFrame(rows)
        comp.to_csv(out / "calibration_before_after_claim_table.csv", index=False)

        labels = comp["base_model"].astype(str).tolist()
        x = np.arange(len(comp))
        width = 0.35

        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        b1 = ax.bar(x - width/2, comp["raw_ece"], width, label="Raw ECE")
        b2 = ax.bar(x + width/2, comp["cal_ece"], width, label="Spatial calibrated ECE")
        ax.set_title("Confidence Calibration Before and After Spatial Calibration")
        ax.set_ylabel("ECE (lower is better)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        ax.legend(frameon=False, fontsize=8)

        for bars in [b1, b2]:
            for b in bars:
                val = b.get_height()
                if np.isfinite(val):
                    ax.text(b.get_x() + b.get_width()/2, val, f"{val:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)

        fig.tight_layout()
        fig.savefig(out / "fig_B_spatial_calibration_confidence_improvement_ECE.png", dpi=600, bbox_inches="tight")
        fig.savefig(out / "fig_B_spatial_calibration_confidence_improvement_ECE.pdf", bbox_inches="tight")
        plt.close(fig)

        # Delta plot: negative values are improvements for ECE/Brier.
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        x = np.arange(len(comp))
        width = 0.25
        ax.bar(x - width, comp["delta_ece"], width, label="ΔECE")
        ax.bar(x, comp["delta_fg_ece"], width, label="ΔFG-ECE")
        ax.bar(x + width, comp["delta_brier"], width, label="ΔBrier")
        ax.axhline(0, linewidth=0.8)
        ax.set_title("Change in Confidence Metrics After Spatial Calibration")
        ax.set_ylabel("Calibrated - Raw (negative is better)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig_C_calibration_delta_confidence_metrics.png", dpi=600, bbox_inches="tight")
        fig.savefig(out / "fig_C_calibration_delta_confidence_metrics.pdf", bbox_inches="tight")
        plt.close(fig)

        # -----------------------------------------------------
        # Figure D: Single paper dashboard focused on the story.
        # -----------------------------------------------------
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

        # Raw Dice ranking
        raw_plot = raw.sort_values("dice", ascending=False).reset_index(drop=True)
        axes[0].bar(raw_plot["base_model"].astype(str), raw_plot["dice"].astype(float))
        axes[0].set_title("(a) Raw Dice Ranking")
        axes[0].set_ylabel("Dice")
        axes[0].set_ylim(0, 1.05)
        axes[0].tick_params(axis="x", rotation=25, labelsize=7)
        axes[0].grid(axis="y", linewidth=0.4, alpha=0.5)

        # ECE before/after for highlighted model if available, else first model
        selected = highlight_model if highlight_model in comp["base_model"].values else comp.iloc[0]["base_model"]
        one = comp[comp["base_model"] == selected].iloc[0]
        axes[1].bar(["Raw", "Spatial calibrated"], [one["raw_ece"], one["cal_ece"]])
        axes[1].set_title("(b) ECE Improvement")
        axes[1].set_ylabel("ECE")
        axes[1].grid(axis="y", linewidth=0.4, alpha=0.5)

        # Dice stability after calibration
        axes[2].bar(["Raw Dice", "Calibrated Dice"], [one["raw_dice"], one["cal_dice"]])
        axes[2].set_title("(c) Segmentation Stability")
        axes[2].set_ylabel("Dice")
        axes[2].set_ylim(0, 1.05)
        axes[2].grid(axis="y", linewidth=0.4, alpha=0.5)

        fig.suptitle("Summary of Segmentation and Calibration Findings", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / "fig_D_single_story_dashboard_plain_best_calibration_confidence.png", dpi=600, bbox_inches="tight")
        fig.savefig(out / "fig_D_single_story_dashboard_plain_best_calibration_confidence.pdf", bbox_inches="tight")
        plt.close(fig)


# =========================================================
# CLEAN IEEE FIGURES - OVERRIDES OLD MESSY FIGURES
# =========================================================
def _short_model_name(name: str) -> str:
    mapping = {
        "CNN no boundary": "CNN\nNo boundary",
        "CNN standard boundary": "CNN\nStandard boundary",
        "Proposed Plain CNN + Entropy Boundary": "Proposed CNN\nEntropy boundary",
        "BNN proposed boundary": "BNN\nProposed boundary",
    }
    return mapping.get(str(name), str(name).replace(" + ", "\n+ ").replace(" boundary", "\nboundary"))


def _save_fig(fig, out_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _bar_label(ax, bars, fmt="{:.3f}", fontsize=8):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.text(b.get_x() + b.get_width()/2, h + 0.01, fmt.format(h),
                    ha="center", va="bottom", fontsize=fontsize)


def _raw_only(df: pd.DataFrame) -> pd.DataFrame:
    raw = df[df["calibration"].astype(str).str.lower().eq("raw")].copy()
    if raw.empty:
        raw = df.copy()
    return raw


def plot_clean_segmentation_raw(df: pd.DataFrame, out_dir: Path) -> None:
    raw = _raw_only(df).sort_values("dice", ascending=False).reset_index(drop=True)
    labels = [_short_model_name(x) for x in raw["base_model"]]
    x = np.arange(len(raw)); width = 0.34
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    b1 = ax.bar(x - width/2, raw["dice"].astype(float), width, label="Dice")
    b2 = ax.bar(x + width/2, raw["iou"].astype(float), width, label="IoU")
    _bar_label(ax, b1); _bar_label(ax, b2)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Score (higher is better)")
    ax.set_title("Raw Segmentation Performance")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", linewidth=0.4, alpha=0.45)
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, out_dir, "clean_fig1_raw_segmentation_dice_iou")


def plot_clean_mask_distance(df: pd.DataFrame, out_dir: Path) -> None:
    raw = _raw_only(df).copy()
    metric = "mask_error" if "mask_error" in raw.columns else None
    if metric is None:
        raw["mask_error"] = 1.0 - raw["dice"].astype(float)
    raw = raw.sort_values("mask_error", ascending=True).reset_index(drop=True)
    labels = [_short_model_name(x) for x in raw["base_model"]]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    bars = ax.bar(np.arange(len(raw)), raw["mask_error"].astype(float))
    _bar_label(ax, bars, fmt="{:.3f}")
    ax.set_ylim(0, max(0.60, float(raw["mask_error"].max()) + 0.08))
    ax.set_ylabel("Mask error = 1 - Dice (lower is better)")
    ax.set_title("Distance Between Predicted Mask and Ground Truth")
    ax.set_xticks(np.arange(len(raw))); ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", linewidth=0.4, alpha=0.45)
    _save_fig(fig, out_dir, "clean_fig2_prediction_gt_mask_error")


def plot_clean_calibration_ece(df: pd.DataFrame, out_dir: Path) -> None:
    raw = df[df["calibration"].astype(str).str.lower().eq("raw")].copy()
    spatial = df[df["calibration"].astype(str).str.lower().eq("spatial")].copy()
    if raw.empty or spatial.empty:
        return
    rows = []
    for base in raw["base_model"].unique():
        r = raw[raw["base_model"].eq(base)].iloc[0]
        s = spatial[spatial["base_model"].eq(base)]
        if not s.empty:
            s = s.iloc[0]
            rows.append({"base_model": base, "raw_ece": r["ece"], "spatial_ece": s["ece"]})
    d = pd.DataFrame(rows).sort_values("raw_ece")
    labels = [_short_model_name(x) for x in d["base_model"]]
    x = np.arange(len(d)); width = 0.34
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    b1 = ax.bar(x - width/2, d["raw_ece"].astype(float), width, label="Raw ECE")
    b2 = ax.bar(x + width/2, d["spatial_ece"].astype(float), width, label="Spatial ECE")
    _bar_label(ax, b1, fmt="{:.3f}"); _bar_label(ax, b2, fmt="{:.3f}")
    ax.set_ylabel("ECE (lower is better)")
    ax.set_title("Calibration Before and After Spatial Scaling")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", linewidth=0.4, alpha=0.45)
    ax.legend(frameon=False, ncol=2)
    _save_fig(fig, out_dir, "clean_fig3_ece_raw_vs_spatial")


def plot_clean_case_groups(df: pd.DataFrame, out_dir: Path) -> None:
    raw = _raw_only(df).copy()
    raw = raw.sort_values("dice", ascending=False).reset_index(drop=True)
    labels = [_short_model_name(x) for x in raw["base_model"]]
    x = np.arange(len(raw)); width = 0.25
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for i, col in enumerate(["best_cases", "mild_cases", "worst_cases"]):
        if col not in raw.columns: continue
        vals = raw[col].astype(float)
        bars = ax.bar(x + (i - 1) * width, vals, width, label=col.replace("_cases", ""))
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                ax.text(b.get_x()+b.get_width()/2, h+1, f"{int(h)}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Number of test cases")
    ax.set_title("Case Quality Distribution Using Raw Predictions")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", linewidth=0.4, alpha=0.45)
    ax.legend(frameon=False, ncol=3)
    _save_fig(fig, out_dir, "clean_fig4_case_quality_distribution")


def plot_clean_error_breakdown(df: pd.DataFrame, out_dir: Path) -> None:
    raw = _raw_only(df).copy()
    needed = ["fp_pixels", "fn_pixels"]
    if not all(c in raw.columns for c in needed):
        return
    raw = raw.sort_values("dice", ascending=False).reset_index(drop=True)
    labels = [_short_model_name(x) for x in raw["base_model"]]
    x = np.arange(len(raw)); width = 0.34
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    b1 = ax.bar(x - width/2, raw["fp_pixels"].astype(float), width, label="False-positive pixels")
    b2 = ax.bar(x + width/2, raw["fn_pixels"].astype(float), width, label="False-negative pixels")
    ax.set_ylabel("Average pixels per case")
    ax.set_title("Prediction Error Breakdown Against Ground Truth")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", linewidth=0.4, alpha=0.45)
    ax.legend(frameon=False, ncol=1)
    _save_fig(fig, out_dir, "clean_fig5_fp_fn_error_breakdown")


def save_paper_comparison_figures(df: pd.DataFrame, out_dir: str, highlight_model: str = None) -> None:
    """Clean replacement for the old dashboard figures. Saves one message per figure."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    plot_clean_segmentation_raw(df, out)
    plot_clean_mask_distance(df, out)
    plot_clean_calibration_ece(df, out)
    plot_clean_case_groups(df, out)
    plot_clean_error_breakdown(df, out)

    # Keep CSV for the mask-distance figure.
    raw = _raw_only(df).copy()
    if "mask_error" not in raw.columns:
        raw["mask_error"] = 1.0 - raw["dice"].astype(float)
    cols = [c for c in [
        "base_model", "calibration", "dice", "iou", "mask_error", "hd95", "assd",
        "area_abs_diff_pct", "centroid_distance_px", "fp_pixels", "fn_pixels",
        "ece", "fg_ece", "brier", "best_cases", "mild_cases", "worst_cases"
    ] if c in raw.columns]
    raw[cols].to_csv(out / "clean_raw_model_summary_for_paper.csv", index=False)


# =========================================================
# COMBINED RELIABILITY FIGURES FOR ALL MODELS
# =========================================================
def _short_model_name(name: str) -> str:
    mapping = {
        "CNN no boundary": "CNN-NoB",
        "CNN standard boundary": "CNN-StdB",
        "Proposed Plain CNN + Entropy Boundary": "Proposed CNN",
        "BNN proposed boundary": "BNN",
    }
    return mapping.get(str(name), str(name).replace("Proposed Plain CNN + Entropy Boundary", "Proposed CNN"))


def plot_foreground_probability_reliability(rel_df: pd.DataFrame, out_path: str, title: str) -> None:
    """Single-model full-range foreground probability reliability plot."""
    valid = rel_df.dropna(subset=["confidence", "accuracy"])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, label="Perfect")
    if len(valid) > 0:
        ax.plot(valid["confidence"], valid["accuracy"], marker="o", linewidth=1.5, label="Observed")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted foreground probability")
    ax.set_ylabel("Observed foreground frequency")
    ax.set_title(title)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_combined_reliability_figures(
    df: pd.DataFrame,
    out_dir: str,
    calibration_mode: str = "raw",
) -> None:
    """
    Save all-model reliability plots in one figure.

    These figures are better for the paper than separate reliability plots because
    every model appears on the same axes.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = df[df["calibration"] == calibration_mode].copy()
    if d.empty:
        return

    # ---------- Predicted-class confidence reliability: x in [0.5, 1.0]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", linewidth=1.2, label="Perfect calibration")
    for _, row in d.iterrows():
        p = Path(row["result_dir"]) / "reliability_bins.csv"
        if not p.exists():
            continue
        r = pd.read_csv(p).dropna(subset=["confidence", "accuracy"])
        if len(r) == 0:
            continue
        ax.plot(r["confidence"], r["accuracy"], marker="o", linewidth=1.4, label=_short_model_name(row["base_model"]))
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"Combined Predicted-Class Reliability ({calibration_mode})")
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"combined_predicted_class_reliability_{calibration_mode}.png", dpi=600, bbox_inches="tight")
    fig.savefig(out / f"combined_predicted_class_reliability_{calibration_mode}.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------- Foreground probability reliability: x in [0, 1]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", linewidth=1.2, label="Perfect calibration")
    for _, row in d.iterrows():
        p = Path(row["result_dir"]) / "fullrange_foreground_probability_bins.csv"
        if not p.exists():
            # Backward compatibility: old runs did not save this file.
            continue
        r = pd.read_csv(p).dropna(subset=["confidence", "accuracy"])
        if len(r) == 0:
            continue
        ax.plot(r["confidence"], r["accuracy"], marker="o", linewidth=1.4, label=_short_model_name(row["base_model"]))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted foreground probability")
    ax.set_ylabel("Observed foreground frequency")
    ax.set_title(f"Combined Foreground Probability Reliability ({calibration_mode})")
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"combined_foreground_probability_reliability_{calibration_mode}.png", dpi=600, bbox_inches="tight")
    fig.savefig(out / f"combined_foreground_probability_reliability_{calibration_mode}.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------- Compact metric table/bar for ECE comparison
    cols = ["base_model", "ece", "fg_ece"]
    if "fg_prob_ece" in d.columns:
        cols.append("fg_prob_ece")
    m = d[cols].copy()
    m["model_short"] = m["base_model"].map(_short_model_name)
    x = np.arange(len(m))
    width = 0.25
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(x - width, m["ece"].astype(float), width, label="Pred-class ECE")
    ax.bar(x, m["fg_ece"].astype(float), width, label="FG confidence ECE")
    if "fg_prob_ece" in m.columns:
        ax.bar(x + width, m["fg_prob_ece"].astype(float), width, label="FG probability ECE")
    ax.set_xticks(x)
    ax.set_xticklabels(m["model_short"], rotation=20, ha="right")
    ax.set_ylabel("ECE (lower is better)")
    ax.set_title(f"Combined Calibration Error ({calibration_mode})")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"combined_calibration_error_{calibration_mode}.png", dpi=600, bbox_inches="tight")
    fig.savefig(out / f"combined_calibration_error_{calibration_mode}.pdf", bbox_inches="tight")
    plt.close(fig)



def save_combined_gt_vs_pred_confidence_curves(
    df: pd.DataFrame,
    out_dir: str,
    calibration_mode: str = "raw",
) -> None:
    """
    Save combined GT-vs-predicted confidence curves for all models.

    Output figures:
      1. Actual vs Predicted Confidence Curve for predicted-class confidence.
      2. Foreground Actual vs Predicted Probability Curve over [0,1].
      3. Foreground Confidence Curve over [0.5,1.0].
      4. Calibration-gap curves for predicted-class and foreground probability.

    These are the combined version of the separate plots you generated earlier,
    so every model appears on the same axis for direct comparison.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = df[df["calibration"] == calibration_mode].copy()
    if d.empty:
        return

    # -----------------------------------------------------
    # 1) Combined predicted-class actual vs predicted curve
    # confidence = max(p, 1-p), actual = pixel correctness
    # -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", linewidth=1.2, label="Perfect calibration")
    plotted = 0
    for _, row in d.iterrows():
        path = Path(row["result_dir"]) / "reliability_bins.csv"
        if not path.exists():
            continue
        r = pd.read_csv(path).dropna(subset=["confidence", "accuracy"])
        if r.empty:
            continue
        ax.plot(r["confidence"], r["accuracy"], marker="o", linewidth=1.5,
                label=_short_model_name(row["base_model"]))
        plotted += 1
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Actual pixel accuracy")
    ax.set_title(f"Actual vs Predicted Confidence Curve ({calibration_mode})")
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    if plotted:
        fig.savefig(out / f"combined_actual_vs_predicted_confidence_curve_{calibration_mode}.png", dpi=600, bbox_inches="tight")
        fig.savefig(out / f"combined_actual_vs_predicted_confidence_curve_{calibration_mode}.pdf", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------
    # 2) Combined full-range foreground GT-vs-predicted curve
    # x = predicted lesion probability p, y = actual GT foreground frequency
    # This is the easiest plot to explain in the paper.
    # -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", linewidth=1.2, label="Perfect calibration")
    plotted = 0
    for _, row in d.iterrows():
        path = Path(row["result_dir"]) / "fullrange_foreground_probability_bins.csv"
        if not path.exists():
            continue
        r = pd.read_csv(path).dropna(subset=["confidence", "accuracy"])
        if r.empty:
            continue
        ax.plot(r["confidence"], r["accuracy"], marker="o", linewidth=1.5,
                label=_short_model_name(row["base_model"]))
        plotted += 1
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted foreground probability")
    ax.set_ylabel("Actual ground-truth foreground frequency")
    ax.set_title(f"Foreground GT vs Predicted Probability Curve ({calibration_mode})")
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    if plotted:
        fig.savefig(out / f"combined_foreground_gt_vs_predicted_probability_curve_{calibration_mode}.png", dpi=600, bbox_inches="tight")
        fig.savefig(out / f"combined_foreground_gt_vs_predicted_probability_curve_{calibration_mode}.pdf", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------
    # 3) Combined foreground confidence curve over GT foreground pixels
    # x = predicted confidence on GT lesion pixels, y = actual lesion accuracy
    # -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", linewidth=1.2, label="Perfect calibration")
    plotted = 0
    for _, row in d.iterrows():
        path = Path(row["result_dir"]) / "foreground_reliability_bins.csv"
        if not path.exists():
            continue
        r = pd.read_csv(path).dropna(subset=["confidence", "accuracy"])
        if r.empty:
            continue
        ax.plot(r["confidence"], r["accuracy"], marker="o", linewidth=1.5,
                label=_short_model_name(row["base_model"]))
        plotted += 1
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("Predicted foreground confidence")
    ax.set_ylabel("Actual foreground accuracy")
    ax.set_title(f"Foreground Actual vs Predicted Confidence Curve ({calibration_mode})")
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    if plotted:
        fig.savefig(out / f"combined_foreground_actual_vs_predicted_confidence_curve_{calibration_mode}.png", dpi=600, bbox_inches="tight")
        fig.savefig(out / f"combined_foreground_actual_vs_predicted_confidence_curve_{calibration_mode}.pdf", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------
    # 4) Calibration gap by confidence bin: lower is better.
    # -----------------------------------------------------
    for source_file, fig_name, xlabel, title in [
        ("reliability_bins.csv", "combined_predicted_class_calibration_gap", "Predicted confidence", "Predicted-Class Calibration Gap"),
        ("fullrange_foreground_probability_bins.csv", "combined_foreground_probability_calibration_gap", "Predicted foreground probability", "Foreground Probability Calibration Gap"),
    ]:
        fig, ax = plt.subplots(figsize=(6.6, 4.4))
        plotted = 0
        for _, row in d.iterrows():
            path = Path(row["result_dir"]) / source_file
            if not path.exists():
                continue
            r = pd.read_csv(path).dropna(subset=["confidence", "gap"])
            if r.empty:
                continue
            ax.plot(r["confidence"], r["gap"], marker="o", linewidth=1.5,
                    label=_short_model_name(row["base_model"]))
            plotted += 1
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Absolute calibration gap")
        ax.set_title(f"{title} ({calibration_mode})")
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout()
        if plotted:
            fig.savefig(out / f"{fig_name}_{calibration_mode}.png", dpi=600, bbox_inches="tight")
            fig.savefig(out / f"{fig_name}_{calibration_mode}.pdf", bbox_inches="tight")
        plt.close(fig)
