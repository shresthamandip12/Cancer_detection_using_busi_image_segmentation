import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from scipy.ndimage import distance_transform_edt, binary_erosion


EPS = 1e-8


# =========================================================
# BASIC METRICS
# =========================================================
def dice_score(pred, target, eps=1e-8):
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)
    inter = (pred & target).sum()
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return float((2.0 * inter + eps) / (denom + eps))


def iou_score(pred, target, eps=1e-8):
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)
    inter = (pred & target).sum()
    union = (pred | target).sum()
    if union == 0:
        return 1.0
    return float((inter + eps) / (union + eps))


def pixel_accuracy(pred, target):
    return float((pred == target).mean())


def brier_score(prob, target):
    prob = prob.astype(np.float32)
    target = target.astype(np.float32)
    return float(np.mean((prob - target) ** 2))


# =========================================================
# CALIBRATION
# =========================================================
def expected_calibration_error_binary(y_true, y_prob, n_bins=15):
    y_true = y_true.astype(np.float32).reshape(-1)
    y_prob = y_prob.astype(np.float32).reshape(-1)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0

    for i in range(n_bins):
        lo = bins[i]
        hi = bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)

        if mask.sum() == 0:
            continue

        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        gap = abs(acc - conf)

        ece += (mask.sum() / len(y_prob)) * gap
        mce = max(mce, gap)

    return float(ece), float(mce)


def foreground_calibration(y_true, y_prob, n_bins=15, full_range=False):
    y_true = y_true.astype(np.float32).reshape(-1)
    y_prob = y_prob.astype(np.float32).reshape(-1)

    if not full_range:
        mask = y_prob >= 0.5
        if mask.sum() == 0:
            return 0.0, 0.0
        y_true = y_true[mask]
        y_prob = y_prob[mask]

    return expected_calibration_error_binary(y_true, y_prob, n_bins=n_bins)


# =========================================================
# BOUNDARY METRICS
# =========================================================
def _surface_points(mask):
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=bool)
    eroded = binary_erosion(mask, structure=np.ones((3, 3)), border_value=0)
    surface = mask ^ eroded
    return surface


def hd95(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)

    if pred.sum() == 0 and target.sum() == 0:
        return 0.0
    if pred.sum() == 0 or target.sum() == 0:
        return np.nan

    pred_surface = _surface_points(pred)
    target_surface = _surface_points(target)

    dt_target = distance_transform_edt(~target_surface)
    dt_pred = distance_transform_edt(~pred_surface)

    d_pred_to_target = dt_target[pred_surface]
    d_target_to_pred = dt_pred[target_surface]

    if len(d_pred_to_target) == 0 or len(d_target_to_pred) == 0:
        return np.nan

    all_d = np.concatenate([d_pred_to_target, d_target_to_pred], axis=0)
    return float(np.percentile(all_d, 95))


def assd(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)

    if pred.sum() == 0 and target.sum() == 0:
        return 0.0
    if pred.sum() == 0 or target.sum() == 0:
        return np.nan

    pred_surface = _surface_points(pred)
    target_surface = _surface_points(target)

    dt_target = distance_transform_edt(~target_surface)
    dt_pred = distance_transform_edt(~pred_surface)

    d_pred_to_target = dt_target[pred_surface]
    d_target_to_pred = dt_pred[target_surface]

    if len(d_pred_to_target) == 0 or len(d_target_to_pred) == 0:
        return np.nan

    return float((d_pred_to_target.mean() + d_target_to_pred.mean()) / 2.0)


# =========================================================
# POSTPROCESS
# =========================================================
def remove_small_regions(binary_mask, min_size=10):
    import cv2

    binary_mask = binary_mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    cleaned = np.zeros_like(binary_mask)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_size:
            cleaned[labels == i] = 1
    return cleaned.astype(np.uint8)


# =========================================================
# RELIABILITY PLOTS
# =========================================================
def _bin_stats(y_true, y_prob, n_bins=15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers, accs, confs = [], [], []

    for i in range(n_bins):
        lo = bins[i]
        hi = bins[i + 1]

        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)

        if mask.sum() == 0:
            continue

        centers.append((lo + hi) / 2.0)
        confs.append(y_prob[mask].mean())
        accs.append(y_true[mask].mean())

    return np.array(centers), np.array(accs), np.array(confs)


def plot_reliability_family(y_true, y_prob, out_dir, prefix, n_bins=15):
    os.makedirs(out_dir, exist_ok=True)

    y_true = y_true.astype(np.float32).reshape(-1)
    y_prob = y_prob.astype(np.float32).reshape(-1)

    centers, accs, confs = _bin_stats(y_true, y_prob, n_bins=n_bins)
    gaps = np.abs(accs - confs)

    # reliability diagram
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Ideal")
    if len(confs) > 0:
        ax.plot(confs, accs, marker="o", label="Observed accuracy")
        ax.plot(confs, confs, marker="s", label="Predicted confidence")
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"{prefix.replace('_', ' ').title()} reliability diagram")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_reliability_diagram.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # actual vs predicted curve
    fig, ax = plt.subplots(figsize=(6, 5))
    if len(centers) > 0:
        ax.plot(centers, confs, marker="s", label="Predicted confidence")
        ax.plot(centers, accs, marker="o", label="Observed accuracy")
    ax.set_xlabel("Confidence bin center")
    ax.set_ylabel("Value")
    ax.set_title(f"{prefix.replace('_', ' ').title()} actual vs predicted curve")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_actual_vs_predicted_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # gap diagram
    fig, ax = plt.subplots(figsize=(6, 5))
    if len(centers) > 0:
        bars = ax.bar(centers, gaps, width=0.04)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    ax.set_xlabel("Confidence bin center")
    ax.set_ylabel("Absolute gap")
    ax.set_title(f"{prefix.replace('_', ' ').title()} reliability gap diagram")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_reliability_gap_diagram.png"), dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# CASE FIGURE
# =========================================================
def save_case_figure(image_np, gt_np, prob_np, pred_np, out_path, title="Case"):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(image_np, cmap="gray")
    axes[0].set_title("Image")
    axes[1].imshow(gt_np, cmap="gray")
    axes[1].set_title("GT mask")
    axes[2].imshow(prob_np, cmap="gray")
    axes[2].set_title("Probability map")
    axes[3].imshow(pred_np, cmap="gray")
    axes[3].set_title("Predicted mask")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# CORE EVALUATION
# =========================================================
def evaluate_dataset(
    model,
    test_loader,
    device,
    mc_predict_fn,
    threshold=0.5,
    mc_passes=1,
    save_dir="results_eval",
    show_cases=True,
    min_size=10,
    save_case_images=True,
    hard_metadata_path=None,
):
    os.makedirs(save_dir, exist_ok=True)
    plots_dir = os.path.join(save_dir, "plots")
    all_cases_dir = os.path.join(save_dir, "all_cases")
    best_dir = os.path.join(save_dir, "best_cases")
    mild_dir = os.path.join(save_dir, "mild_cases")
    worst_dir = os.path.join(save_dir, "worst_cases")

    for d in [plots_dir, all_cases_dir, best_dir, mild_dir, worst_dir]:
        os.makedirs(d, exist_ok=True)

    case_rows = []
    all_y_true = []
    all_y_prob = []
    case_id = 0

    for images, masks in test_loader:
        images = images.to(device, dtype=torch.float32)
        masks = masks.to(device, dtype=torch.float32)

        probs, var_map, pred_entropy, mutual_info = mc_predict_fn(model, images, mc_passes=mc_passes)

        image_np = images.detach().cpu().numpy()[0, 0]
        gt_np = masks.detach().cpu().numpy()[0, 0]
        prob_np = probs.detach().cpu().numpy()[0, 0]

        gt_bin = (gt_np > 0.5).astype(np.uint8)
        pred_bin = (prob_np >= threshold).astype(np.uint8)
        pred_bin = remove_small_regions(pred_bin, min_size=min_size)

        dsc = dice_score(pred_bin, gt_bin)
        iou = iou_score(pred_bin, gt_bin)
        acc = pixel_accuracy(pred_bin, gt_bin)
        bri = brier_score(prob_np, gt_bin)
        hd = hd95(pred_bin, gt_bin)
        asd_val = assd(pred_bin, gt_bin)

        gt_empty = int(gt_bin.sum() == 0)
        pred_empty = int(pred_bin.sum() == 0)
        false_positive_flag = int(gt_empty == 1 and pred_bin.sum() > 0)

        lesion_area_percentage = float(gt_bin.mean() * 100.0)
        gt_area_pixels = int(gt_bin.sum())
        pred_area_pixels = int(pred_bin.sum())

        if dsc >= 0.7:
            group = "best_cases"
        elif dsc >= 0.3:
            group = "mild_cases"
        else:
            group = "worst_cases"

        case_rows.append({
            "case_id": case_id,
            "dice": dsc,
            "iou": iou,
            "acc": acc,
            "brier": bri,
            "hd95": hd,
            "assd": asd_val,
            "gt_empty": gt_empty,
            "pred_empty": pred_empty,
            "false_positive_flag": false_positive_flag,
            "lesion_area_percentage": lesion_area_percentage,
            "gt_area_pixels": gt_area_pixels,
            "pred_area_pixels": pred_area_pixels,
            "group_post": group,
        })

        all_y_true.append(gt_bin.reshape(-1))
        all_y_prob.append(prob_np.reshape(-1))

        if save_case_images:
            title = f"Case {case_id} | Dice={dsc:.4f} | {group}"
            save_case_figure(
                image_np=image_np,
                gt_np=gt_bin,
                prob_np=prob_np,
                pred_np=pred_bin,
                out_path=os.path.join(all_cases_dir, f"case_{case_id:03d}.png"),
                title=title,
            )

            target_dir = best_dir if group == "best_cases" else mild_dir if group == "mild_cases" else worst_dir
            save_case_figure(
                image_np=image_np,
                gt_np=gt_bin,
                prob_np=prob_np,
                pred_np=pred_bin,
                out_path=os.path.join(target_dir, f"case_{case_id:03d}.png"),
                title=title,
            )

        case_id += 1

    case_df = pd.DataFrame(case_rows)
    case_df.to_csv(os.path.join(save_dir, "case_metrics.csv"), index=False)

    y_true_all = np.concatenate(all_y_true, axis=0)
    y_prob_all = np.concatenate(all_y_prob, axis=0)

    ece, mce = expected_calibration_error_binary(y_true_all, y_prob_all, n_bins=15)
    fg_ece, fg_mce = foreground_calibration(y_true_all, y_prob_all, n_bins=15, full_range=False)
    full_fg_ece, full_fg_mce = foreground_calibration(y_true_all, y_prob_all, n_bins=15, full_range=True)

    plot_reliability_family(y_true_all, y_prob_all, plots_dir, "overall")

    fg_mask = y_prob_all >= 0.5
    if fg_mask.sum() > 0:
        plot_reliability_family(y_true_all[fg_mask], y_prob_all[fg_mask], plots_dir, "foreground")

    plot_reliability_family(y_true_all, y_prob_all, plots_dir, "fullrange_foreground")

    group_summary = (
        case_df.groupby("group_post")
        .agg(
            count=("case_id", "count"),
            mean_dice=("dice", "mean"),
            mean_iou=("iou", "mean"),
            mean_acc=("acc", "mean"),
            mean_brier=("brier", "mean"),
            mean_hd95=("hd95", "mean"),
            mean_assd=("assd", "mean"),
        )
        .reset_index()
        .rename(columns={"group_post": "group"})
    )
    group_summary.to_csv(os.path.join(save_dir, "group_summary.csv"), index=False)

    overall = {
        "total_cases": int(len(case_df)),
        "avg_dice": float(case_df["dice"].mean()),
        "avg_iou": float(case_df["iou"].mean()),
        "avg_acc": float(case_df["acc"].mean()),
        "avg_brier": float(case_df["brier"].mean()),
        "hd95": float(case_df["hd95"].dropna().mean()) if case_df["hd95"].notna().any() else np.nan,
        "assd": float(case_df["assd"].dropna().mean()) if case_df["assd"].notna().any() else np.nan,
        "ece": float(ece),
        "mce": float(mce),
        "fg_ece": float(fg_ece),
        "fg_mce": float(fg_mce),
        "fullrange_fg_ece": float(full_fg_ece),
        "fullrange_fg_mce": float(full_fg_mce),
        "best_cases_count": int((case_df["group_post"] == "best_cases").sum()),
        "mild_cases_count": int((case_df["group_post"] == "mild_cases").sum()),
        "worst_cases_count": int((case_df["group_post"] == "worst_cases").sum()),
        "dice_zero_cases": int((case_df["dice"] == 0).sum()),
        "empty_cases": int((case_df["gt_empty"] == 1).sum()),
        "false_positive_empty_cases": int(case_df.loc[case_df["gt_empty"] == 1, "false_positive_flag"].sum()),
        "postprocess_min_size": int(min_size),
    }

    with open(os.path.join(save_dir, "overall_summary.json"), "w") as f:
        json.dump(overall, f, indent=2)

    return overall