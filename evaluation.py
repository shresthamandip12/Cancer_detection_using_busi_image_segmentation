import os
import csv
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt

import torch


EPS = 1e-8



# Reviewer-specific, explicitly defined lesion-only surface metrics.
def lesion_surface_distances(pred, gt):
    """Symmetric HD95 and ASSD in resized-image pixels. NaN for empty predictions/GT."""
    from scipy.ndimage import binary_erosion, distance_transform_edt
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    if not pred.any() or not gt.any():
        return float('nan'), float('nan')
    ps = pred & ~binary_erosion(pred)
    gs = gt & ~binary_erosion(gt)
    dp = distance_transform_edt(~ps)[gs]
    dg = distance_transform_edt(~gs)[ps]
    distances = np.concatenate((dp, dg))
    return float(np.percentile(distances, 95)), float(distances.mean())


def component_statistics(binary_mask, minimum_area):
    from scipy.ndimage import label
    if minimum_area < 1:
        raise ValueError('component_min_area must be >= 1')
    labels, n = label(np.asarray(binary_mask, dtype=bool), structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(labels.ravel())[1:]
    return int(n), int(np.count_nonzero(sizes >= minimum_area)), int(sizes.max()) if sizes.size else 0


def save_reviewer_outputs(cases, save_dir, minimum_area):
    import json
    import csv
    from pathlib import Path
    out = Path(save_dir)
    cols = ('case_id','source_index','diagnosis','dice','raw_dice','hd95','assd',
            'raw_hd95','raw_assd','gt_empty','empty_lesion_prediction',
            'raw_component_count','raw_surviving_component_count','raw_largest_component_area',
            'normal_fp_component_threshold','false_positive_flag')
    with (out / 'reviewer_per_case.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=cols);w.writeheader()
        for c in cases:w.writerow({k:c[k] for k in cols})
    lesion=[c for c in cases if not c['gt_empty']]
    normal=[c for c in cases if c['gt_empty']]
    def mean_sd(values):
        a=np.asarray(values,dtype=float)
        a=a[np.isfinite(a)]
        return {'mean':float(a.mean()) if len(a) else None,
                'sd':float(a.std(ddof=1)) if len(a)>1 else None,
                'n_valid':int(len(a))}
    result={'n_cases':len(cases),'n_lesion':len(lesion),'n_normal':len(normal),
            'component_min_area_pixels':minimum_area,
            'lesion_only_dice':mean_sd([c['dice'] for c in lesion]),
            'lesion_only_hd95_px':mean_sd([c['hd95'] for c in lesion]),
            'lesion_only_assd_px':mean_sd([c['assd'] for c in lesion]),
            'lesion_empty_prediction_count':sum(c['empty_lesion_prediction'] for c in lesion),
            'normal_fp_count_postprocessed':sum(c['false_positive_flag'] for c in normal),
            'normal_fp_count_component_threshold':sum(c['normal_fp_component_threshold'] for c in normal),
            'normal_fp_count_raw_any_pixel':sum(c['raw_component_count']>0 for c in normal),
            'diagnosis':{label:mean_sd([c['dice'] for c in cases if c['diagnosis']==label])
                         for label in ('benign','malignant','normal')}}
    (out/'reviewer_summary.json').write_text(json.dumps(result,indent=2))

def dice_score(pred, target, smooth=1e-6):
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()

    return (2.0 * intersection + smooth) / (union + smooth)


def iou_score(pred, target, smooth=1e-6):
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection

    return (intersection + smooth) / (union + smooth)


def accuracy_score(pred, target):
    return (pred == target).mean()


def brier_score(prob, target):
    prob = prob.astype(np.float32)
    target = target.astype(np.float32)
    return np.mean((prob - target) ** 2)


def compute_predicted_class_ece(prob, target, n_bins=10):
    """
    Predicted-class calibration for binary segmentation.

    For each pixel:
    - predicted class = 1 if prob >= 0.5 else 0
    - confidence = prob if predicted foreground else 1 - prob
    - correctness = whether predicted class matches target

    Important:
    This confidence is max(prob, 1-prob), so populated bins will
    naturally start from 0.5, not 0.0.
    """
    prob = prob.flatten().astype(np.float32)
    target = target.flatten().astype(np.float32)

    pred = (prob >= 0.5).astype(np.float32)
    conf = np.where(pred == 1, prob, 1.0 - prob)
    correct = (pred == target).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0

    bin_accs = []
    bin_confs = []
    bin_counts = []

    for i in range(n_bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (conf >= left) & (conf <= right)
        else:
            mask = (conf >= left) & (conf < right)

        if mask.sum() == 0:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
            bin_counts.append(0)
            continue

        bin_conf = conf[mask]
        bin_correct = correct[mask]

        acc = bin_correct.mean()
        avg_conf = bin_conf.mean()
        frac = mask.mean()

        gap = abs(acc - avg_conf)
        ece += frac * gap
        mce = max(mce, gap)

        bin_accs.append(acc)
        bin_confs.append(avg_conf)
        bin_counts.append(mask.sum())

    return ece, mce, np.array(bin_accs), np.array(bin_confs), np.array(bin_counts)


def compute_foreground_ece(prob, target, n_bins=10):
    """
    Foreground-only calibration:
    use only pixels predicted as foreground (prob >= 0.5).
    """
    prob = prob.flatten().astype(np.float32)
    target = target.flatten().astype(np.float32)

    fg_mask = prob >= 0.5

    if fg_mask.sum() == 0:
        zeros = np.zeros(n_bins, dtype=np.float32)
        return 0.0, 0.0, zeros, zeros, np.zeros(n_bins, dtype=int)

    fg_prob = prob[fg_mask]
    fg_target = target[fg_mask]

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0

    bin_accs = []
    bin_confs = []
    bin_counts = []

    total = len(fg_prob)

    for i in range(n_bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (fg_prob >= left) & (fg_prob <= right)
        else:
            mask = (fg_prob >= left) & (fg_prob < right)

        if mask.sum() == 0:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
            bin_counts.append(0)
            continue

        bin_prob = fg_prob[mask]
        bin_target = fg_target[mask]

        acc = bin_target.mean()
        conf = bin_prob.mean()
        frac = mask.sum() / max(total, 1)

        gap = abs(acc - conf)
        ece += frac * gap
        mce = max(mce, gap)

        bin_accs.append(acc)
        bin_confs.append(conf)
        bin_counts.append(mask.sum())

    return ece, mce, np.array(bin_accs), np.array(bin_confs), np.array(bin_counts)


def compute_foreground_probability_calibration(prob, target, n_bins=10):
    """
    Full-range foreground probability calibration over [0, 1].

    This uses raw foreground probability directly, not predicted-class confidence.
    So this plot can meaningfully occupy bins below 0.5 as well.
    """
    prob = prob.flatten().astype(np.float32)
    target = target.flatten().astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0

    bin_accs = []
    bin_confs = []
    bin_counts = []

    total = len(prob)

    for i in range(n_bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (prob >= left) & (prob <= right)
        else:
            mask = (prob >= left) & (prob < right)

        if mask.sum() == 0:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
            bin_counts.append(0)
            continue

        bin_prob = prob[mask]
        bin_target = target[mask]

        acc = bin_target.mean()
        conf = bin_prob.mean()
        frac = mask.sum() / max(total, 1)

        gap = abs(acc - conf)
        ece += frac * gap
        mce = max(mce, gap)

        bin_accs.append(acc)
        bin_confs.append(conf)
        bin_counts.append(mask.sum())

    return ece, mce, np.array(bin_accs), np.array(bin_confs), np.array(bin_counts)


def _save_publication_reliability_plot(
    bin_accs,
    bin_confs,
    bin_counts,
    ece,
    mce,
    xlabel,
    ylabel,
    title,
    save_path=None,
):
    bin_edges = np.linspace(0.0, 1.0, len(bin_accs) + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    non_empty = bin_counts > 0

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        linewidth=2,
        label="Perfect calibration",
    )

    ax.plot(
        bin_centers[non_empty],
        bin_accs[non_empty],
        marker="o",
        markersize=7,
        linewidth=2,
        label="Observed accuracy",
    )

    ax.plot(
        bin_centers[non_empty],
        bin_confs[non_empty],
        marker="s",
        markersize=5,
        linewidth=1.5,
        alpha=0.85,
        label="Average confidence",
    )

    ax2 = ax.twinx()
    ax2.bar(
        bin_centers,
        bin_counts,
        width=0.08,
        alpha=0.20,
        label="Bin count",
    )
    ax2.set_ylabel("Bin count", fontsize=12)
    ax2.tick_params(axis="y", labelsize=10)
    ax2.set_ylim(0, max(bin_counts) * 1.15 if np.max(bin_counts) > 0 else 1)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(f"{title}\nECE = {ece:.4f}, MCE = {mce:.4f}", fontsize=14)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, alpha=0.3)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=10)

    fig.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=500, bbox_inches="tight")
    plt.close()


def plot_reliability_diagram(prob, target, save_path=None, title="Predicted-Class Reliability Diagram"):
    ece, mce, bin_accs, bin_confs, bin_counts = compute_predicted_class_ece(
        prob, target, n_bins=10
    )

    _save_publication_reliability_plot(
        bin_accs=bin_accs,
        bin_confs=bin_confs,
        bin_counts=bin_counts,
        ece=ece,
        mce=mce,
        xlabel="Predicted confidence",
        ylabel="Observed accuracy",
        title=title,
        save_path=save_path,
    )

    return ece, mce, bin_accs, bin_confs, bin_counts


def plot_foreground_reliability_diagram(prob, target, save_path=None, title="Foreground Reliability Diagram"):
    ece, mce, bin_accs, bin_confs, bin_counts = compute_foreground_ece(
        prob, target, n_bins=10
    )

    _save_publication_reliability_plot(
        bin_accs=bin_accs,
        bin_confs=bin_confs,
        bin_counts=bin_counts,
        ece=ece,
        mce=mce,
        xlabel="Predicted foreground confidence",
        ylabel="Observed foreground accuracy",
        title=title,
        save_path=save_path,
    )

    return ece, mce, bin_accs, bin_confs, bin_counts


def plot_fullrange_foreground_probability_reliability(
    prob,
    target,
    save_path=None,
    title="Full-Range Foreground Probability Reliability Diagram",
):
    ece, mce, bin_accs, bin_confs, bin_counts = compute_foreground_probability_calibration(
        prob, target, n_bins=10
    )

    _save_publication_reliability_plot(
        bin_accs=bin_accs,
        bin_confs=bin_confs,
        bin_counts=bin_counts,
        ece=ece,
        mce=mce,
        xlabel="Foreground probability",
        ylabel="Observed foreground frequency",
        title=title,
        save_path=save_path,
    )

    return ece, mce, bin_accs, bin_confs, bin_counts


def plot_calibration_gap_diagram(bin_accs, bin_confs, bin_counts, save_path=None, title="Calibration Gap Diagram"):
    bin_edges = np.linspace(0.0, 1.0, len(bin_accs) + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    gaps = np.abs(bin_accs - bin_confs)
    non_empty = bin_counts > 0

    plt.figure(figsize=(8, 6))
    plt.bar(bin_centers[non_empty], gaps[non_empty], width=0.08, alpha=0.75)
    plt.xlabel("Confidence bin", fontsize=12)
    plt.ylabel("Absolute calibration gap", fontsize=12)
    plt.title(title, fontsize=14)
    plt.xlim(0, 1)
    plt.ylim(0, max(gaps[non_empty]) * 1.15 if np.any(non_empty) else 1)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=500, bbox_inches="tight")
    plt.close()


def plot_actual_vs_predicted_curve(
    bin_accs,
    bin_confs,
    bin_counts,
    save_path=None,
    title="Actual vs Predicted Confidence Curve",
):
    bin_edges = np.linspace(0.0, 1.0, len(bin_accs) + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    non_empty = bin_counts > 0

    plt.figure(figsize=(8, 6))

    plt.plot(
        bin_centers[non_empty],
        bin_confs[non_empty],
        marker="s",
        linewidth=2,
        label="Predicted Confidence",
    )

    plt.plot(
        bin_centers[non_empty],
        bin_accs[non_empty],
        marker="o",
        linewidth=2,
        label="Actual Accuracy",
    )

    plt.xlabel("Confidence Bin", fontsize=12)
    plt.ylabel("Value", fontsize=12)
    plt.title(title, fontsize=14)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=500, bbox_inches="tight")
    plt.close()


def plot_foreground_actual_vs_predicted_curve(
    bin_accs,
    bin_confs,
    bin_counts,
    save_path=None,
    title="Foreground Actual vs Predicted Confidence Curve",
):
    bin_edges = np.linspace(0.0, 1.0, len(bin_accs) + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    non_empty = bin_counts > 0

    plt.figure(figsize=(8, 6))

    plt.plot(
        bin_centers[non_empty],
        bin_confs[non_empty],
        marker="s",
        linewidth=2,
        label="Predicted Foreground Confidence",
    )

    plt.plot(
        bin_centers[non_empty],
        bin_accs[non_empty],
        marker="o",
        linewidth=2,
        label="Actual Foreground Accuracy",
    )

    plt.xlabel("Confidence Bin", fontsize=12)
    plt.ylabel("Value", fontsize=12)
    plt.title(title, fontsize=14)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=500, bbox_inches="tight")
    plt.close()


def remove_small_regions(mask, min_size=10):
    mask_u8 = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)

    cleaned = np.zeros_like(mask_u8)

    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area >= min_size:
            cleaned[labels == label_id] = 1

    return cleaned.astype(np.uint8)


def fill_holes(mask):
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    h, w = mask_u8.shape

    flood = mask_u8.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)

    flood_inv = cv2.bitwise_not(flood)
    filled = mask_u8 | flood_inv
    return (filled > 0).astype(np.uint8)


def postprocess_prediction(binary_mask, min_size=10, do_fill_holes=True):
    out = remove_small_regions(binary_mask, min_size=min_size)
    if do_fill_holes:
        out = fill_holes(out)
    return out.astype(np.uint8)


def evaluate_binary_mask(pred_mask, gt_mask, prob_map):
    dice = dice_score(pred_mask, gt_mask)
    iou = iou_score(pred_mask, gt_mask)
    acc = accuracy_score(pred_mask, gt_mask)
    brier = brier_score(prob_map, gt_mask)

    ece, mce, _, _, _ = compute_predicted_class_ece(prob_map, gt_mask, n_bins=10)
    fg_ece, fg_mce, _, _, _ = compute_foreground_ece(prob_map, gt_mask, n_bins=10)

    return {
        "dice": dice,
        "iou": iou,
        "acc": acc,
        "brier": brier,
        "ece": ece,
        "mce": mce,
        "fg_ece": fg_ece,
        "fg_mce": fg_mce,
    }


def evaluate_sample(prob_map, gt_mask, threshold=0.5, min_size=10):
    prob_map = prob_map.squeeze().astype(np.float32)
    gt_mask = gt_mask.squeeze().astype(np.uint8)

    raw_pred = (prob_map >= threshold).astype(np.uint8)
    post_pred = postprocess_prediction(raw_pred, min_size=min_size, do_fill_holes=True)

    raw_metrics = evaluate_binary_mask(raw_pred, gt_mask, prob_map)
    post_metrics = evaluate_binary_mask(post_pred, gt_mask, prob_map)

    return {
        "raw_pred": raw_pred,
        "pred": post_pred,
        "raw_dice": raw_metrics["dice"],
        "raw_iou": raw_metrics["iou"],
        "raw_acc": raw_metrics["acc"],
        "raw_brier": raw_metrics["brier"],
        "raw_ece": raw_metrics["ece"],
        "raw_mce": raw_metrics["mce"],
        "raw_fg_ece": raw_metrics["fg_ece"],
        "raw_fg_mce": raw_metrics["fg_mce"],
        "dice": post_metrics["dice"],
        "iou": post_metrics["iou"],
        "acc": post_metrics["acc"],
        "brier": post_metrics["brier"],
        "ece": post_metrics["ece"],
        "mce": post_metrics["mce"],
        "fg_ece": post_metrics["fg_ece"],
        "fg_mce": post_metrics["fg_mce"],
    }


def visualize_prediction(
    image,
    gt_mask,
    prob_map,
    raw_pred_mask,
    pred_mask,
    var_map=None,
    entropy_map=None,
    mutual_info_map=None,
    title_suffix="",
    save_path=None,
):
    panels = [
        image.squeeze(),
        gt_mask.squeeze(),
        prob_map.squeeze(),
        raw_pred_mask.squeeze(),
        pred_mask.squeeze(),
    ]
    titles = [
        "Input",
        "Ground Truth",
        "Mean Probability",
        "Raw Prediction",
        title_suffix if title_suffix else "Postprocessed Prediction",
    ]
    cmaps = ["gray", "gray", "jet", "gray", "gray"]

    if var_map is not None:
        panels.append(var_map.squeeze())
        titles.append("Variance")
        cmaps.append("magma")

    if entropy_map is not None:
        panels.append(entropy_map.squeeze())
        titles.append("Predictive Entropy")
        cmaps.append("inferno")

    if mutual_info_map is not None:
        panels.append(mutual_info_map.squeeze())
        titles.append("Mutual Information")
        cmaps.append("viridis")

    plt.figure(figsize=(4 * len(panels), 4))

    for idx, (panel, title, cmap) in enumerate(zip(panels, titles, cmaps), start=1):
        plt.subplot(1, len(panels), idx)
        plt.imshow(panel, cmap=cmap)
        plt.title(title, fontsize=11)
        plt.axis("off")

    plt.tight_layout()

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path, dpi=400, bbox_inches="tight")

    plt.close()


def save_case_metrics_csv(sample_results, csv_path, total_cases):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    fieldnames = [
        "sample_index", "source_index", "diagnosis", "hd95", "assd", "raw_hd95", "raw_assd",
        "empty_lesion_prediction", "raw_component_count", "raw_surviving_component_count",
        "raw_largest_component_area", "normal_fp_component_threshold",
        "case_id",
        "case_percentage",
        "raw_dice",
        "raw_iou",
        "raw_acc",
        "raw_brier",
        "raw_ece",
        "raw_mce",
        "raw_fg_ece",
        "raw_fg_mce",
        "dice",
        "iou",
        "acc",
        "brier",
        "ece",
        "mce",
        "fg_ece",
        "fg_mce",
        "mean_variance",
        "mean_entropy",
        "mean_mutual_info",
        "lesion_area_pixels",
        "lesion_area_percentage",
        "group_post",
        "group_raw",
        "pred_area_pixels",
        "gt_empty",
        "false_positive_flag",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, case in enumerate(sample_results, start=1):
            case_percentage = (idx / total_cases) * 100.0

            writer.writerow({
                "sample_index": case["sample_index"],
                **{k: case[k] for k in ("source_index", "diagnosis", "hd95", "assd", "raw_hd95", "raw_assd", "empty_lesion_prediction", "raw_component_count", "raw_surviving_component_count", "raw_largest_component_area", "normal_fp_component_threshold")},
                "case_id": case["case_id"],
                "case_percentage": f"{case_percentage:.2f}",
                "raw_dice": f"{case['raw_dice']:.6f}",
                "raw_iou": f"{case['raw_iou']:.6f}",
                "raw_acc": f"{case['raw_acc']:.6f}",
                "raw_brier": f"{case['raw_brier']:.6f}",
                "raw_ece": f"{case['raw_ece']:.6f}",
                "raw_mce": f"{case['raw_mce']:.6f}",
                "raw_fg_ece": f"{case['raw_fg_ece']:.6f}",
                "raw_fg_mce": f"{case['raw_fg_mce']:.6f}",
                "dice": f"{case['dice']:.6f}",
                "iou": f"{case['iou']:.6f}",
                "acc": f"{case['acc']:.6f}",
                "brier": f"{case['brier']:.6f}",
                "ece": f"{case['ece']:.6f}",
                "mce": f"{case['mce']:.6f}",
                "fg_ece": f"{case['fg_ece']:.6f}",
                "fg_mce": f"{case['fg_mce']:.6f}",
                "mean_variance": f"{case['mean_variance']:.6f}",
                "mean_entropy": f"{case['mean_entropy']:.6f}",
                "mean_mutual_info": f"{case['mean_mutual_info']:.6f}",
                "lesion_area_pixels": int(case["lesion_area_pixels"]),
                "lesion_area_percentage": f"{case['lesion_area_percentage']:.6f}",
                "group_post": case["group"],
                "group_raw": case["group_raw"],
                "pred_area_pixels": int(case["pred_area_pixels"]),
                "gt_empty": int(case["gt_empty"]),
                "false_positive_flag": int(case["false_positive_flag"]),
            })


def save_group_summary_csv(sample_results, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    total_cases = len(sample_results)
    group_names = ["worst_cases", "mild_cases", "best_cases"]

    fieldnames = [
        "group",
        "count",
        "percentage",
        "avg_raw_dice",
        "avg_raw_iou",
        "avg_raw_ece",
        "avg_raw_fg_ece",
        "avg_dice",
        "avg_iou",
        "avg_acc",
        "avg_brier",
        "avg_ece",
        "avg_mce",
        "avg_fg_ece",
        "avg_fg_mce",
        "avg_mean_variance",
        "avg_mean_entropy",
        "avg_mean_mutual_info",
        "avg_lesion_area_percentage",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for group in group_names:
            group_cases = [x for x in sample_results if x["group"] == group]
            count = len(group_cases)
            percentage = (count / total_cases * 100.0) if total_cases > 0 else 0.0

            if count > 0:
                writer.writerow({
                    "group": group,
                    "count": count,
                    "percentage": f"{percentage:.2f}",
                    "avg_raw_dice": f"{np.mean([x['raw_dice'] for x in group_cases]):.6f}",
                    "avg_raw_iou": f"{np.mean([x['raw_iou'] for x in group_cases]):.6f}",
                    "avg_raw_ece": f"{np.mean([x['raw_ece'] for x in group_cases]):.6f}",
                    "avg_raw_fg_ece": f"{np.mean([x['raw_fg_ece'] for x in group_cases]):.6f}",
                    "avg_dice": f"{np.mean([x['dice'] for x in group_cases]):.6f}",
                    "avg_iou": f"{np.mean([x['iou'] for x in group_cases]):.6f}",
                    "avg_acc": f"{np.mean([x['acc'] for x in group_cases]):.6f}",
                    "avg_brier": f"{np.mean([x['brier'] for x in group_cases]):.6f}",
                    "avg_ece": f"{np.mean([x['ece'] for x in group_cases]):.6f}",
                    "avg_mce": f"{np.mean([x['mce'] for x in group_cases]):.6f}",
                    "avg_fg_ece": f"{np.mean([x['fg_ece'] for x in group_cases]):.6f}",
                    "avg_fg_mce": f"{np.mean([x['fg_mce'] for x in group_cases]):.6f}",
                    "avg_mean_variance": f"{np.mean([x['mean_variance'] for x in group_cases]):.6f}",
                    "avg_mean_entropy": f"{np.mean([x['mean_entropy'] for x in group_cases]):.6f}",
                    "avg_mean_mutual_info": f"{np.mean([x['mean_mutual_info'] for x in group_cases]):.6f}",
                    "avg_lesion_area_percentage": f"{np.mean([x['lesion_area_percentage'] for x in group_cases]):.6f}",
                })
            else:
                writer.writerow({
                    "group": group,
                    "count": 0,
                    "percentage": "0.00",
                    "avg_raw_dice": "0.000000",
                    "avg_raw_iou": "0.000000",
                    "avg_raw_ece": "0.000000",
                    "avg_raw_fg_ece": "0.000000",
                    "avg_dice": "0.000000",
                    "avg_iou": "0.000000",
                    "avg_acc": "0.000000",
                    "avg_brier": "0.000000",
                    "avg_ece": "0.000000",
                    "avg_mce": "0.000000",
                    "avg_fg_ece": "0.000000",
                    "avg_fg_mce": "0.000000",
                    "avg_mean_variance": "0.000000",
                    "avg_mean_entropy": "0.000000",
                    "avg_mean_mutual_info": "0.000000",
                    "avg_lesion_area_percentage": "0.000000",
                })


def save_overall_summary_json(metrics_dict, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(metrics_dict, f, indent=4)


def save_hard_case_metadata(sample_results, save_path):
    hard_meta = {}

    for case in sample_results:
        hard_meta[str(case["sample_index"])] = {
            "dice": float(case["dice"]),
            "raw_dice": float(case["raw_dice"]),
            "lesion_area_percentage": float(case["lesion_area_percentage"]),
            "lesion_area_pixels": int(case["lesion_area_pixels"]),
            "pred_area_pixels": int(case["pred_area_pixels"]),
            "gt_empty": bool(case["gt_empty"]),
            "false_positive_flag": bool(case["false_positive_flag"]),
        }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(hard_meta, f, indent=4)


def assign_case_group(dice_value):
    if dice_value < 0.30:
        return "worst_cases"
    elif dice_value < 0.70:
        return "mild_cases"
    else:
        return "best_cases"


def evaluate_dataset(
    model,
    test_loader,
    device,
    mc_predict_fn,
    threshold=0.5,
    mc_passes=10,
    save_dir="results",
    show_cases=True,
    min_size=10,
    save_case_images=True,
    hard_metadata_path=None,
    case_labels=None,
    case_indices=None,
    component_min_area=10,
    save_prediction_masks=False,
):
    os.makedirs(save_dir, exist_ok=True)

    all_cases_dir = os.path.join(save_dir, "all_cases")
    worst_dir = os.path.join(save_dir, "worst_cases")
    mild_dir = os.path.join(save_dir, "mild_cases")
    best_dir = os.path.join(save_dir, "best_cases")

    raw_rank_dir = os.path.join(save_dir, "raw_ranked_cases")
    post_rank_dir = os.path.join(save_dir, "post_ranked_cases")

    os.makedirs(all_cases_dir, exist_ok=True)
    os.makedirs(worst_dir, exist_ok=True)
    os.makedirs(mild_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)
    os.makedirs(raw_rank_dir, exist_ok=True)
    os.makedirs(post_rank_dir, exist_ok=True)

    all_probs = []
    all_targets = []
    sample_results = []

    model.eval()
    case_counter = 0

    with torch.no_grad():
        for _, (images, masks) in enumerate(test_loader):
            images = images.to(device, dtype=torch.float32)
            masks = masks.to(device, dtype=torch.float32)

            mean_prob, var_map, predictive_entropy, mutual_info = mc_predict_fn(
                model, images, mc_passes=mc_passes
            )

            images_np = images.cpu().numpy()
            masks_np = masks.cpu().numpy()
            probs_np = mean_prob.cpu().numpy()
            vars_np = var_map.cpu().numpy()
            entropy_np = predictive_entropy.cpu().numpy()
            mi_np = mutual_info.cpu().numpy()

            for i in range(images_np.shape[0]):
                case_counter += 1
                sample_index = len(sample_results)

                result = evaluate_sample(
                    prob_map=probs_np[i, 0],
                    gt_mask=masks_np[i, 0],
                    threshold=threshold,
                    min_size=min_size,
                )

                lesion_area_pixels = int(masks_np[i, 0].sum())
                lesion_area_percentage = float(masks_np[i, 0].mean() * 100.0)
                pred_area_pixels = int(result["pred"].sum())
                gt_empty = lesion_area_pixels == 0
                false_positive_flag = bool(gt_empty and pred_area_pixels > 0)

                diagnosis = (case_labels[sample_index] if case_labels is not None else
                             ('normal' if gt_empty else 'unknown'))
                source_index = (int(case_indices[sample_index]) if case_indices is not None else sample_index)
                raw_mask = np.asarray(result["raw_pred"] > 0, dtype=bool)
                post_mask = np.asarray(result["pred"] > 0, dtype=bool)
                gt_binary = np.asarray(masks_np[i, 0] > 0.5, dtype=bool)
                hd95, assd = lesion_surface_distances(post_mask, gt_binary)
                raw_hd95, raw_assd = lesion_surface_distances(raw_mask, gt_binary)
                components, surviving, largest = component_statistics(raw_mask, component_min_area)
                if save_prediction_masks:
                    mask_dir = os.path.join(save_dir, 'prediction_masks')
                    os.makedirs(mask_dir, exist_ok=True)
                    np.savez_compressed(os.path.join(mask_dir, f'case_{case_counter:03d}.npz'),
                                        raw_pred=raw_mask.astype(np.uint8), pred=post_mask.astype(np.uint8),
                                        gt=gt_binary.astype(np.uint8), prob=probs_np[i, 0].astype(np.float32))
                group_name = assign_case_group(result["dice"])
                group_raw = assign_case_group(result["raw_dice"])

                case_data = {
                    "sample_index": sample_index,
                    "source_index": source_index,
                    "diagnosis": str(diagnosis),
                    "hd95": hd95, "assd": assd,
                    "raw_hd95": raw_hd95, "raw_assd": raw_assd,
                    "empty_lesion_prediction": bool(gt_binary.any() and not post_mask.any()),
                    "raw_component_count": components,
                    "raw_surviving_component_count": surviving,
                    "raw_largest_component_area": largest,
                    "normal_fp_component_threshold": bool(gt_empty and surviving > 0),
                    "case_id": case_counter,
                    "image": images_np[i, 0],
                    "gt": masks_np[i, 0],
                    "prob": probs_np[i, 0],
                    "raw_pred": result["raw_pred"],
                    "pred": result["pred"],
                    "var": vars_np[i, 0],
                    "entropy": entropy_np[i, 0],
                    "mutual_info": mi_np[i, 0],
                    "mean_variance": float(vars_np[i, 0].mean()),
                    "mean_entropy": float(entropy_np[i, 0].mean()),
                    "mean_mutual_info": float(mi_np[i, 0].mean()),
                    "lesion_area_pixels": lesion_area_pixels,
                    "lesion_area_percentage": lesion_area_percentage,
                    "pred_area_pixels": pred_area_pixels,
                    "gt_empty": gt_empty,
                    "false_positive_flag": false_positive_flag,
                    "raw_dice": result["raw_dice"],
                    "raw_iou": result["raw_iou"],
                    "raw_acc": result["raw_acc"],
                    "raw_brier": result["raw_brier"],
                    "raw_ece": result["raw_ece"],
                    "raw_mce": result["raw_mce"],
                    "raw_fg_ece": result["raw_fg_ece"],
                    "raw_fg_mce": result["raw_fg_mce"],
                    "dice": result["dice"],
                    "iou": result["iou"],
                    "acc": result["acc"],
                    "brier": result["brier"],
                    "ece": result["ece"],
                    "mce": result["mce"],
                    "fg_ece": result["fg_ece"],
                    "fg_mce": result["fg_mce"],
                    "group": group_name,
                    "group_raw": group_raw,
                }

                sample_results.append(case_data)

                all_probs.append(probs_np[i, 0].flatten())
                all_targets.append(masks_np[i, 0].flatten())

                if save_case_images:
                    title_suffix = (
                        f"Postprocessed Prediction\n"
                        f"Dice={result['dice']:.3f} | IoU={result['iou']:.3f}"
                    )

                    all_case_path = os.path.join(
                        all_cases_dir,
                        f"case_{case_counter:03d}_dice_{result['dice']:.3f}.png"
                    )

                    grouped_case_path = os.path.join(
                        save_dir,
                        group_name,
                        f"case_{case_counter:03d}_dice_{result['dice']:.3f}.png"
                    )

                    visualize_prediction(
                        case_data["image"],
                        case_data["gt"],
                        case_data["prob"],
                        case_data["raw_pred"],
                        case_data["pred"],
                        var_map=case_data["var"],
                        entropy_map=case_data["entropy"],
                        mutual_info_map=case_data["mutual_info"],
                        title_suffix=title_suffix,
                        save_path=all_case_path,
                    )

                    visualize_prediction(
                        case_data["image"],
                        case_data["gt"],
                        case_data["prob"],
                        case_data["raw_pred"],
                        case_data["pred"],
                        var_map=case_data["var"],
                        entropy_map=case_data["entropy"],
                        mutual_info_map=case_data["mutual_info"],
                        title_suffix=title_suffix,
                        save_path=grouped_case_path,
                    )

    save_reviewer_outputs(sample_results, save_dir, component_min_area)
    all_probs = np.concatenate(all_probs)
    all_targets = np.concatenate(all_targets)

    avg_raw_dice = np.mean([x["raw_dice"] for x in sample_results])
    avg_raw_iou = np.mean([x["raw_iou"] for x in sample_results])
    avg_dice = np.mean([x["dice"] for x in sample_results])
    avg_iou = np.mean([x["iou"] for x in sample_results])
    avg_acc = np.mean([x["acc"] for x in sample_results])
    avg_brier = np.mean([x["brier"] for x in sample_results])

    overall_ece, overall_mce, bin_accs, bin_confs, bin_counts = compute_predicted_class_ece(
        all_probs, all_targets, n_bins=10
    )
    overall_fg_ece, overall_fg_mce, fg_bin_accs, fg_bin_confs, fg_bin_counts = compute_foreground_ece(
        all_probs, all_targets, n_bins=10
    )

    full_fg_ece, full_fg_mce, full_fg_bin_accs, full_fg_bin_confs, full_fg_bin_counts = compute_foreground_probability_calibration(
        all_probs, all_targets, n_bins=10
    )

    sample_results_post = sorted(sample_results, key=lambda x: x["dice"])
    sample_results_raw = sorted(sample_results, key=lambda x: x["raw_dice"])

    num_worst = sum(1 for x in sample_results_post if x["group"] == "worst_cases")
    num_mild = sum(1 for x in sample_results_post if x["group"] == "mild_cases")
    num_best = sum(1 for x in sample_results_post if x["group"] == "best_cases")
    total_cases = len(sample_results_post)

    pct_worst = (num_worst / total_cases * 100.0) if total_cases > 0 else 0.0
    pct_mild = (num_mild / total_cases * 100.0) if total_cases > 0 else 0.0
    pct_best = (num_best / total_cases * 100.0) if total_cases > 0 else 0.0

    print("\n========== TEST RESULTS ==========")
    print(f"Total Cases          : {total_cases}")
    print(f"Average Raw Dice     : {avg_raw_dice:.4f}")
    print(f"Average Raw IoU      : {avg_raw_iou:.4f}")
    print(f"Average Dice         : {avg_dice:.4f}")
    print(f"Average IoU          : {avg_iou:.4f}")
    print(f"Average Acc          : {avg_acc:.4f}")
    print(f"Average Brier        : {avg_brier:.4f}")
    print(f"Overall ECE          : {overall_ece:.4f}")
    print(f"Overall MCE          : {overall_mce:.4f}")
    print(f"Overall FG-ECE       : {overall_fg_ece:.4f}")
    print(f"Overall FG-MCE       : {overall_fg_mce:.4f}")
    print(f"Full-Range FG-ECE    : {full_fg_ece:.4f}")
    print(f"Full-Range FG-MCE    : {full_fg_mce:.4f}")

    print("\n========== CASE GROUP COUNTS (POSTPROCESSED DICE) ==========")
    print(f"Worst Cases : {num_worst} ({pct_worst:.2f}%)")
    print(f"Mild Cases  : {num_mild} ({pct_mild:.2f}%)")
    print(f"Best Cases  : {num_best} ({pct_best:.2f}%)")

    reliability_path = os.path.join(save_dir, "reliability_diagram.png")
    fg_reliability_path = os.path.join(save_dir, "foreground_reliability_diagram.png")
    full_fg_reliability_path = os.path.join(save_dir, "fullrange_foreground_probability_reliability.png")

    gap_path = os.path.join(save_dir, "reliability_gap_diagram.png")
    fg_gap_path = os.path.join(save_dir, "foreground_reliability_gap_diagram.png")
    full_fg_gap_path = os.path.join(save_dir, "fullrange_foreground_probability_gap_diagram.png")

    actual_vs_pred_path = os.path.join(save_dir, "actual_vs_predicted_curve.png")
    fg_actual_vs_pred_path = os.path.join(save_dir, "foreground_actual_vs_predicted_curve.png")
    full_fg_actual_vs_pred_path = os.path.join(save_dir, "fullrange_foreground_actual_vs_predicted_curve.png")

    plot_reliability_diagram(
        all_probs,
        all_targets,
        save_path=reliability_path,
        title="Predicted-Class Reliability Diagram",
    )

    plot_foreground_reliability_diagram(
        all_probs,
        all_targets,
        save_path=fg_reliability_path,
        title="Foreground Reliability Diagram",
    )

    plot_fullrange_foreground_probability_reliability(
        all_probs,
        all_targets,
        save_path=full_fg_reliability_path,
        title="Full-Range Foreground Probability Reliability Diagram",
    )

    plot_calibration_gap_diagram(
        bin_accs,
        bin_confs,
        bin_counts,
        save_path=gap_path,
        title="Predicted-Class Calibration Gap Diagram",
    )

    plot_calibration_gap_diagram(
        fg_bin_accs,
        fg_bin_confs,
        fg_bin_counts,
        save_path=fg_gap_path,
        title="Foreground Calibration Gap Diagram",
    )

    plot_calibration_gap_diagram(
        full_fg_bin_accs,
        full_fg_bin_confs,
        full_fg_bin_counts,
        save_path=full_fg_gap_path,
        title="Full-Range Foreground Probability Calibration Gap Diagram",
    )

    plot_actual_vs_predicted_curve(
        bin_accs,
        bin_confs,
        bin_counts,
        save_path=actual_vs_pred_path,
        title="Actual vs Predicted Confidence Curve",
    )

    plot_foreground_actual_vs_predicted_curve(
        fg_bin_accs,
        fg_bin_confs,
        fg_bin_counts,
        save_path=fg_actual_vs_pred_path,
        title="Foreground Actual vs Predicted Confidence Curve",
    )

    plot_foreground_actual_vs_predicted_curve(
        full_fg_bin_accs,
        full_fg_bin_confs,
        full_fg_bin_counts,
        save_path=full_fg_actual_vs_pred_path,
        title="Full-Range Foreground Actual vs Predicted Curve",
    )

    csv_path = os.path.join(save_dir, "case_metrics.csv")
    save_case_metrics_csv(sample_results_post, csv_path, total_cases)

    group_csv_path = os.path.join(save_dir, "group_summary.csv")
    save_group_summary_csv(sample_results_post, group_csv_path)

    overall_summary_path = os.path.join(save_dir, "overall_summary.json")
    save_overall_summary_json(
        {
            "total_cases": total_cases,
            "avg_raw_dice": float(avg_raw_dice),
            "avg_raw_iou": float(avg_raw_iou),
            "avg_dice": float(avg_dice),
            "avg_iou": float(avg_iou),
            "avg_acc": float(avg_acc),
            "avg_brier": float(avg_brier),
            "overall_ece": float(overall_ece),
            "overall_mce": float(overall_mce),
            "overall_fg_ece": float(overall_fg_ece),
            "overall_fg_mce": float(overall_fg_mce),
            "fullrange_fg_ece": float(full_fg_ece),
            "fullrange_fg_mce": float(full_fg_mce),
            "worst_cases_count": int(num_worst),
            "mild_cases_count": int(num_mild),
            "best_cases_count": int(num_best),
            "worst_cases_percentage": float(pct_worst),
            "mild_cases_percentage": float(pct_mild),
            "best_cases_percentage": float(pct_best),
            "postprocess_min_size": int(min_size),
        },
        overall_summary_path,
    )

    if hard_metadata_path is not None:
        save_hard_case_metadata(sample_results, hard_metadata_path)
        print(f"Saved hard-case metadata to         : {hard_metadata_path}")

    print(f"\nSaved case metrics CSV to           : {csv_path}")
    print(f"Saved group summary CSV to          : {group_csv_path}")
    print(f"Saved overall summary to            : {overall_summary_path}")
    print(f"Saved reliability diagram to        : {reliability_path}")
    print(f"Saved foreground reliability to     : {fg_reliability_path}")
    print(f"Saved full-range fg reliability to  : {full_fg_reliability_path}")
    print(f"Saved reliability gap diagram to    : {gap_path}")
    print(f"Saved foreground gap diagram to     : {fg_gap_path}")
    print(f"Saved full-range fg gap diagram to  : {full_fg_gap_path}")
    print(f"Saved actual vs predicted curve to  : {actual_vs_pred_path}")
    print(f"Saved fg actual vs predicted curve  : {fg_actual_vs_pred_path}")
    print(f"Saved full-range fg act-vs-pred to  : {full_fg_actual_vs_pred_path}")

    if save_case_images:
        print(f"Saved all case images to            : {all_cases_dir}")

    if show_cases and len(sample_results_post) > 0:
        print("\n========== TOP 5 WORST BY POSTPROCESSED DICE ==========")
        for case in sample_results_post[:5]:
            print(
                f"Case {case['case_id']:03d} | "
                f"RawDice={case['raw_dice']:.4f} | "
                f"Dice={case['dice']:.4f} | "
                f"IoU={case['iou']:.4f} | "
                f"ECE={case['ece']:.4f} | "
                f"FG-ECE={case['fg_ece']:.4f} | "
                f"MeanMI={case['mean_mutual_info']:.4f} | "
                f"Lesion%={case['lesion_area_percentage']:.4f} | "
                f"Group={case['group']}"
            )

        print("\n========== TOP 5 WORST BY RAW DICE ==========")
        for case in sample_results_raw[:5]:
            print(
                f"Case {case['case_id']:03d} | "
                f"RawDice={case['raw_dice']:.4f} | "
                f"Dice={case['dice']:.4f} | "
                f"IoU={case['iou']:.4f} | "
                f"ECE={case['ece']:.4f} | "
                f"FG-ECE={case['fg_ece']:.4f} | "
                f"MeanMI={case['mean_mutual_info']:.4f} | "
                f"Lesion%={case['lesion_area_percentage']:.4f} | "
                f"RawGroup={case['group_raw']}"
            )

        print("\n========== TOP 5 BEST BY POSTPROCESSED DICE ==========")
        for case in sample_results_post[-5:][::-1]:
            print(
                f"Case {case['case_id']:03d} | "
                f"RawDice={case['raw_dice']:.4f} | "
                f"Dice={case['dice']:.4f} | "
                f"IoU={case['iou']:.4f} | "
                f"ECE={case['ece']:.4f} | "
                f"FG-ECE={case['fg_ece']:.4f} | "
                f"MeanMI={case['mean_mutual_info']:.4f} | "
                f"Lesion%={case['lesion_area_percentage']:.4f} | "
                f"Group={case['group']}"
            )

    return {
        "avg_raw_dice": avg_raw_dice,
        "avg_raw_iou": avg_raw_iou,
        "avg_dice": avg_dice,
        "avg_iou": avg_iou,
        "avg_acc": avg_acc,
        "avg_brier": avg_brier,
        "ece": overall_ece,
        "mce": overall_mce,
        "fg_ece": overall_fg_ece,
        "fg_mce": overall_fg_mce,
        "fullrange_fg_ece": full_fg_ece,
        "fullrange_fg_mce": full_fg_mce,
        "sample_results_post": sample_results_post,
        "sample_results_raw": sample_results_raw,
    }