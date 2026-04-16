import os
from typing import List, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def remove_small_regions(mask, min_size=40):
    mask = mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    cleaned = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_size:
            cleaned[labels == i] = 1

    return cleaned


def remove_border_components(mask, border_margin=6):
    mask = mask.astype(np.uint8)
    if mask.sum() == 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape
    cleaned = np.zeros_like(mask, dtype=np.uint8)

    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        ww = stats[i, cv2.CC_STAT_WIDTH]
        hh = stats[i, cv2.CC_STAT_HEIGHT]

        touches_border = (
            x <= border_margin
            or y <= border_margin
            or (x + ww) >= (w - border_margin)
            or (y + hh) >= (h - border_margin)
        )

        if not touches_border:
            cleaned[labels == i] = 1

    return cleaned


def keep_largest_component(mask):
    mask = mask.astype(np.uint8)
    if mask.sum() == 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    largest_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    cleaned[labels == largest_idx] = 1
    return cleaned


def postprocess_prediction(mask, min_size=40, border_margin=6, keep_largest=True):
    mask = mask.astype(np.uint8)
    mask = remove_small_regions(mask, min_size=min_size)
    mask = remove_border_components(mask, border_margin=border_margin)

    if keep_largest and mask.sum() > 0:
        mask = keep_largest_component(mask)

    return mask.astype(np.uint8)


@torch.no_grad()
def _get_prob_maps(dataset, models, device):
    samples = []

    is_ensemble = isinstance(models, Sequence) and not isinstance(models, torch.nn.Module)
    model_list = list(models) if is_ensemble else [models]

    for model in model_list:
        model.eval()

    for idx in range(len(dataset)):
        img, true_mask = dataset[idx]
        inp = img.unsqueeze(0).to(device)

        img_np = img.squeeze().cpu().numpy().astype(np.float32)
        true_np = true_mask.squeeze().cpu().numpy().astype(np.uint8)

        if len(model_list) == 1:
            logits = model_list[0](inp)
            prob_raw = torch.sigmoid(logits).squeeze().cpu().numpy().astype(np.float32)
        else:
            probs = []
            for model in model_list:
                logits = model(inp)
                prob = torch.sigmoid(logits).squeeze().cpu().numpy().astype(np.float32)
                probs.append(prob)
            prob_raw = np.mean(np.stack(probs, axis=0), axis=0).astype(np.float32)

        samples.append(
            {
                "index": idx,
                "image": img_np,
                "prob_raw": np.clip(prob_raw, 0.0, 1.0),
                "true_mask": true_np,
            }
        )

    return samples


def _build_raw_pred(prob_raw, threshold=0.50):
    pred = (prob_raw >= threshold).astype(np.uint8)
    pred = postprocess_prediction(
        pred,
        min_size=40,
        border_margin=6,
        keep_largest=True,
    )
    return pred


def evaluate_segmentation(
    test_dataset,
    models,
    device,
    md,
    mf,
    val_dataset=None,
    calibration_params=None,
    raw_threshold=0.50,
):
    test_samples = _get_prob_maps(test_dataset, models, device)

    raw_results = []
    per_case_results: List[dict] = []

    for s in test_samples:
        img_np = s["image"]
        prob_raw = s["prob_raw"]
        true_np = s["true_mask"]

        pred_raw = _build_raw_pred(prob_raw, threshold=raw_threshold)

        dice_raw, iou_raw, acc_raw, prec_raw, rec_raw = mf.compute_metrics(pred_raw, true_np)
        bf1_raw = mf.compute_boundary_f1(pred_raw, true_np)
        hd95_raw = mf.compute_hd95(pred_raw, true_np)
        assd_raw = mf.compute_assd(pred_raw, true_np)
        ece_raw = mf.compute_ece(prob_raw, true_np)
        mce_raw = mf.compute_mce(prob_raw, true_np)
        brier_raw = mf.brier_score(prob_raw, true_np)

        raw_results.append(
            [dice_raw, iou_raw, acc_raw, bf1_raw, hd95_raw, assd_raw, ece_raw, mce_raw, brier_raw]
        )

        per_case_results.append(
            {
                "index": s["index"],
                "image": img_np,
                "prob_raw": prob_raw,
                "true_mask": true_np,
                "pred_raw": pred_raw,
                "dice_raw": dice_raw,
                "iou_raw": iou_raw,
                "acc_raw": acc_raw,
                "precision_raw": prec_raw,
                "recall_raw": rec_raw,
                "boundary_f1_raw": bf1_raw,
                "hd95_raw": hd95_raw,
                "assd_raw": assd_raw,
                "ece_raw": ece_raw,
                "mce_raw": mce_raw,
                "brier_raw": brier_raw,
            }
        )

    raw_results = np.array(raw_results, dtype=np.float32)
    avg_raw = raw_results.mean(axis=0)

    print("\n========== DATASET RESULTS ==========")
    print(f"\n--- Dice ---\nRaw:  {avg_raw[0]:.4f}")
    print(f"\n--- IoU ---\nRaw:  {avg_raw[1]:.4f}")
    print(f"\n--- Accuracy ---\nRaw:  {avg_raw[2]:.4f}")
    print(f"\n--- Boundary F1 ---\nRaw:  {avg_raw[3]:.4f}")
    print(f"\n--- HD95 ---\nRaw:  {avg_raw[4]:.4f}")
    print(f"\n--- ASSD ---\nRaw:  {avg_raw[5]:.4f}")
    print(f"\n--- ECE ---\nRaw:  {avg_raw[6]:.4f}")
    print(f"\n--- MCE ---\nRaw:  {avg_raw[7]:.4f}")
    print(f"\n--- Brier ---\nRaw:  {avg_raw[8]:.4f}")
    print(f"\n--- Raw Threshold Used ---\nRaw:  {raw_threshold:.2f}")

    return {
        "avg_raw": avg_raw,
        "per_case_results": per_case_results,
        "raw_threshold": raw_threshold,
    }


def save_results_to_csv(results, output_dir="thesis_results_fixed_resize"):
    os.makedirs(output_dir, exist_ok=True)

    avg_raw = results["avg_raw"]

    summary_df = pd.DataFrame(
        [
            {
                "Method": "Ensemble Raw BNN + Boundary Aware Spatial Training + FP Suppression",
                "Threshold": results["raw_threshold"],
                "Dice": avg_raw[0],
                "IoU": avg_raw[1],
                "Accuracy": avg_raw[2],
                "Boundary_F1": avg_raw[3],
                "HD95": avg_raw[4],
                "ASSD": avg_raw[5],
                "ECE": avg_raw[6],
                "MCE": avg_raw[7],
                "Brier": avg_raw[8],
            }
        ]
    )
    summary_df.to_csv(os.path.join(output_dir, "summary_results.csv"), index=False)

    rows = []
    for r in results["per_case_results"]:
        rows.append(
            {
                "index": r["index"],
                "dice_raw": r["dice_raw"],
                "iou_raw": r["iou_raw"],
                "acc_raw": r["acc_raw"],
                "precision_raw": r["precision_raw"],
                "recall_raw": r["recall_raw"],
                "boundary_f1_raw": r["boundary_f1_raw"],
                "hd95_raw": r["hd95_raw"],
                "assd_raw": r["assd_raw"],
                "ece_raw": r["ece_raw"],
                "mce_raw": r["mce_raw"],
                "brier_raw": r["brier_raw"],
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "per_case_results.csv"), index=False)
    print(f"\nSaved CSV results to: {output_dir}")


def summarize_improvements(results):
    summary = {
        "total_samples": int(len(results["per_case_results"])),
        "mean_dice": float(results["avg_raw"][0]),
        "mean_iou": float(results["avg_raw"][1]),
        "mean_acc": float(results["avg_raw"][2]),
    }

    print("\n========== SUMMARY ==========")
    print(f"Total samples: {summary['total_samples']}")
    print(f"Mean Dice: {summary['mean_dice']:.4f}")
    print(f"Mean IoU: {summary['mean_iou']:.4f}")
    print(f"Mean Accuracy: {summary['mean_acc']:.4f}")
    return summary


def plot_case_comparison(case_result, save_path=None):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(case_result["image"], cmap="gray")
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(case_result["true_mask"], cmap="gray")
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    im = axes[2].imshow(case_result["prob_raw"], cmap="jet", vmin=0, vmax=1)
    axes[2].set_title("Raw Probability")
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].imshow(case_result["pred_raw"], cmap="gray")
    axes[3].set_title(f"Raw Pred\nDice={case_result['dice_raw']:.3f}")
    axes[3].axis("off")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty_case(case_result, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(case_result["image"], cmap="gray")
    axes[0].set_title("Input")
    axes[0].axis("off")

    im1 = axes[1].imshow(case_result["prob_raw"], cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Raw Probability")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(case_result["pred_raw"], cmap="gray")
    axes[2].set_title("Raw Prediction")
    axes[2].axis("off")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_probability_difference_case(case_result, save_path=None):
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    im = ax.imshow(case_result["prob_raw"], cmap="jet", vmin=0, vmax=1)
    ax.set_title("Raw Probability")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(results, save_path=None, bins=10):
    per_case = results["per_case_results"]

    probs = []
    labels = []

    for r in per_case:
        probs.append(r["prob_raw"].reshape(-1))
        labels.append(r["true_mask"].reshape(-1))

    probs = np.concatenate(probs).astype(np.float32)
    labels = np.concatenate(labels).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    bin_centers = []
    bin_accs = []

    for i in range(bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]

        if i == bins - 1:
            mask = (probs >= left) & (probs <= right)
        else:
            mask = (probs >= left) & (probs < right)

        if np.any(mask):
            conf = np.mean(probs[mask])
            acc = np.mean(labels[mask])
            bin_centers.append(conf)
            bin_accs.append(acc)

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "--", label="Perfect Calibration")
    plt.plot(bin_centers, bin_accs, marker="o", label="Raw BNN")
    plt.xlabel("Predicted Confidence")
    plt.ylabel("Observed Accuracy")
    plt.title("Reliability Diagram")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()