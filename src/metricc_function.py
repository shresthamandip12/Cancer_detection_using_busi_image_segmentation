import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


EPS = 1e-8


def compute_metrics(pred_mask, true_mask):
    pred_mask = pred_mask.astype(np.uint8)
    true_mask = true_mask.astype(np.uint8)

    tp = np.sum((pred_mask == 1) & (true_mask == 1))
    tn = np.sum((pred_mask == 0) & (true_mask == 0))
    fp = np.sum((pred_mask == 1) & (true_mask == 0))
    fn = np.sum((pred_mask == 0) & (true_mask == 1))

    dice = (2.0 * tp + EPS) / (2.0 * tp + fp + fn + EPS)
    iou = (tp + EPS) / (tp + fp + fn + EPS)
    acc = (tp + tn + EPS) / (tp + tn + fp + fn + EPS)
    precision = (tp + EPS) / (tp + fp + EPS)
    recall = (tp + EPS) / (tp + fn + EPS)

    return float(dice), float(iou), float(acc), float(precision), float(recall)


def _iter_bins(prob_map, true_mask, bins=10):
    prob_flat = np.clip(prob_map.astype(np.float32).reshape(-1), 0.0, 1.0)
    true_flat = true_mask.astype(np.float32).reshape(-1)
    bin_edges = np.linspace(0.0, 1.0, bins + 1)

    for i in range(bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]
        if i == bins - 1:
            mask = (prob_flat >= left) & (prob_flat <= right)
        else:
            mask = (prob_flat >= left) & (prob_flat < right)
        if np.any(mask):
            yield prob_flat[mask], true_flat[mask]


def compute_ece(prob_map, true_mask, bins=10):
    prob_flat = np.clip(prob_map.astype(np.float32).reshape(-1), 0.0, 1.0)
    total = len(prob_flat)
    ece = 0.0

    for prob_bin, true_bin in _iter_bins(prob_map, true_mask, bins=bins):
        acc = np.mean(true_bin)
        conf = np.mean(prob_bin)
        ece += (len(prob_bin) / total) * abs(acc - conf)

    return float(ece)


def compute_mce(prob_map, true_mask, bins=10):
    mce = 0.0
    for prob_bin, true_bin in _iter_bins(prob_map, true_mask, bins=bins):
        acc = np.mean(true_bin)
        conf = np.mean(prob_bin)
        mce = max(mce, abs(acc - conf))
    return float(mce)


def brier_score(prob_map, true_mask):
    prob_map = np.clip(prob_map.astype(np.float32), 0.0, 1.0)
    true_mask = true_mask.astype(np.float32)
    return float(np.mean((prob_map - true_mask) ** 2))


def _surface(mask):
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return mask
    eroded = binary_erosion(mask)
    return np.logical_xor(mask, eroded)


def _surface_distances(pred_mask, true_mask):
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)

    pred_surface = _surface(pred)
    true_surface = _surface(true)

    if pred_surface.sum() == 0 and true_surface.sum() == 0:
        return np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32)

    if pred_surface.sum() == 0:
        pred_surface = pred
    if true_surface.sum() == 0:
        true_surface = true

    dt_true = distance_transform_edt(~true_surface)
    dt_pred = distance_transform_edt(~pred_surface)

    dist_pred_to_true = dt_true[pred_surface]
    dist_true_to_pred = dt_pred[true_surface]

    if dist_pred_to_true.size == 0:
        dist_pred_to_true = np.array([0.0], dtype=np.float32)
    if dist_true_to_pred.size == 0:
        dist_true_to_pred = np.array([0.0], dtype=np.float32)

    return dist_pred_to_true.astype(np.float32), dist_true_to_pred.astype(np.float32)


def compute_hd95(pred_mask, true_mask):
    d1, d2 = _surface_distances(pred_mask, true_mask)
    return float(max(np.percentile(d1, 95), np.percentile(d2, 95)))


def compute_assd(pred_mask, true_mask):
    d1, d2 = _surface_distances(pred_mask, true_mask)
    return float((d1.mean() + d2.mean()) / 2.0)


def compute_boundary_f1(pred_mask, true_mask, tolerance: int = 2):
    pred_surface = _surface(pred_mask)
    true_surface = _surface(true_mask)

    if pred_surface.sum() == 0 and true_surface.sum() == 0:
        return 1.0
    if pred_surface.sum() == 0 or true_surface.sum() == 0:
        return 0.0

    dt_true = distance_transform_edt(~true_surface)
    dt_pred = distance_transform_edt(~pred_surface)

    pred_match = dt_true[pred_surface] <= tolerance
    true_match = dt_pred[true_surface] <= tolerance

    precision = pred_match.mean() if pred_match.size > 0 else 0.0
    recall = true_match.mean() if true_match.size > 0 else 0.0

    if precision + recall < EPS:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall + EPS))
