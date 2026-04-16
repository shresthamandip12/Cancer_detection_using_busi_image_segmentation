import cv2
import numpy as np
from scipy.special import expit, logit

EPS = 1e-6


def remove_small_regions(mask, min_size: int = 20):
    mask = mask.astype(np.uint8)
    if min_size <= 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask, dtype=np.uint8)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_size:
            cleaned[labels == i] = 1

    return cleaned


def fill_small_holes(mask):
    mask = mask.astype(np.uint8)
    flood = mask.copy()
    h, w = mask.shape
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 1)
    holes = 1 - flood
    return np.clip(mask | holes, 0, 1).astype(np.uint8)


def postprocess_mask(mask, min_size: int = 20, fill_holes: bool = True):
    mask = remove_small_regions(mask, min_size=min_size)
    if fill_holes:
        mask = fill_small_holes(mask)
    return mask.astype(np.uint8)


def apply_temperature_scaling(prob_map, temperature: float = 1.0):
    prob_map = np.clip(prob_map.astype(np.float32), EPS, 1.0 - EPS)
    logits = logit(prob_map)
    scaled_logits = logits / max(float(temperature), EPS)
    prob_scaled = expit(scaled_logits).astype(np.float32)
    return np.clip(prob_scaled, 0.0, 1.0)


def tune_temperature(samples, mf, candidate_temperatures=None):
    if candidate_temperatures is None:
        candidate_temperatures = np.arange(0.6, 3.05, 0.1)

    best_temp = 1.0
    best_score = float("inf")

    for temp in candidate_temperatures:
        eces = []
        briers = []

        for s in samples:
            prob_scaled = apply_temperature_scaling(s["prob_raw"], temperature=temp)
            eces.append(mf.compute_ece(prob_scaled, s["true_mask"]))
            briers.append(mf.brier_score(prob_scaled, s["true_mask"]))

        score = float(np.mean(eces)) + 0.25 * float(np.mean(briers))

        if score < best_score:
            best_score = score
            best_temp = float(temp)

    return best_temp, best_score


def _normalize(arr):
    arr = arr.astype(np.float32)
    mn = float(arr.min())
    mx = float(arr.max())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn + 1e-8)


def _grad_mag(arr):
    gx = cv2.Sobel(arr.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(arr.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return _normalize(mag)


def boundary_map_from_prob(prob_map, predictive_entropy=None):
    prob_edge = _grad_mag(prob_map)

    if predictive_entropy is None:
        return prob_edge.astype(np.float32)

    entropy_edge = _grad_mag(predictive_entropy)
    boundary = 0.7 * prob_edge + 0.3 * entropy_edge
    return _normalize(boundary).astype(np.float32)


def build_uncertainty_map(
    predictive_entropy,
    mutual_info=None,
    variance=None,
    entropy_weight: float = 0.60,
    mi_weight: float = 0.30,
    variance_weight: float = 0.10,
):
    entropy_n = _normalize(predictive_entropy)
    out = entropy_weight * entropy_n

    if mutual_info is not None:
        out = out + mi_weight * _normalize(mutual_info)
    if variance is not None:
        out = out + variance_weight * _normalize(variance)

    return _normalize(out).astype(np.float32)


def build_boundary_refinement_mask(
    prob_base,
    uncertainty_map,
    boundary_map,
    uncertainty_percentile: float = 85.0,
    boundary_percentile: float = 60.0,
):
    uncertainty_thresh = np.percentile(uncertainty_map, uncertainty_percentile)
    boundary_thresh = np.percentile(boundary_map, boundary_percentile)

    uncertain_pixels = uncertainty_map >= uncertainty_thresh
    boundary_pixels = boundary_map >= boundary_thresh

    # predicted boundary band from current probability
    pred_mask = (prob_base >= 0.5).astype(np.uint8)
    kernel = np.ones((5, 5), dtype=np.uint8)
    dilated = cv2.dilate(pred_mask, kernel, iterations=1)
    eroded = cv2.erode(pred_mask, kernel, iterations=1)
    boundary_band = (dilated - eroded) > 0

    use_mask = uncertain_pixels & boundary_pixels & boundary_band
    return use_mask.astype(np.uint8)


def refine_probabilities_before_threshold(
    prob_map,
    uncertainty_map,
    boundary_map,
    temperature: float = 1.0,
    uncertainty_percentile: float = 85.0,
    refine_strength: float = 0.80,
    smooth_kernel: int = 3,
    preserve_low: float = 0.02,
    preserve_high: float = 0.98,
):
    prob_base = apply_temperature_scaling(prob_map, temperature=temperature)
    prob_base = np.clip(prob_base.astype(np.float32), 0.0, 1.0)

    uncertainty_map = _normalize(uncertainty_map)
    boundary_map = _normalize(boundary_map)

    use_mask = build_boundary_refinement_mask(
        prob_base=prob_base,
        uncertainty_map=uncertainty_map,
        boundary_map=boundary_map,
        uncertainty_percentile=uncertainty_percentile,
        boundary_percentile=60.0,
    ).astype(bool)

    k = int(max(3, smooth_kernel))
    if k % 2 == 0:
        k += 1

    local_mean = cv2.GaussianBlur(prob_base, (k, k), 0)

    local_strength = refine_strength * uncertainty_map * boundary_map
    local_strength = np.clip(local_strength, 0.0, 1.0)
    local_strength[~use_mask] = 0.0

    prob_refined = prob_base.copy()
    prob_refined[use_mask] = (
        prob_base[use_mask]
        + local_strength[use_mask] * (local_mean[use_mask] - prob_base[use_mask])
    )

    confident_low = prob_base <= preserve_low
    confident_high = prob_base >= preserve_high
    prob_refined[confident_low] = prob_base[confident_low]
    prob_refined[confident_high] = prob_base[confident_high]

    prob_refined = np.clip(prob_refined, 0.0, 1.0)

    aux = {
        "prob_base": prob_base.astype(np.float32),
        "uncertainty_map": uncertainty_map.astype(np.float32),
        "boundary_map": boundary_map.astype(np.float32),
        "use_mask": use_mask.astype(np.uint8),
        "refined_strength": local_strength.astype(np.float32),
    }
    return prob_refined.astype(np.float32), aux


def pre_mask_spatial_calibration(
    prob_map,
    predictive_entropy,
    mutual_info=None,
    variance=None,
    temperature: float = 1.0,
    uncertainty_percentile: float = 85.0,
    refine_strength: float = 0.80,
    smooth_kernel: int = 3,
    preserve_low: float = 0.02,
    preserve_high: float = 0.98,
):
    boundary_map = boundary_map_from_prob(
        prob_map=prob_map,
        predictive_entropy=predictive_entropy,
    )

    uncertainty_map = build_uncertainty_map(
        predictive_entropy=predictive_entropy,
        mutual_info=mutual_info,
        variance=variance,
    )

    prob_refined, aux = refine_probabilities_before_threshold(
        prob_map=prob_map,
        uncertainty_map=uncertainty_map,
        boundary_map=boundary_map,
        temperature=temperature,
        uncertainty_percentile=uncertainty_percentile,
        refine_strength=refine_strength,
        smooth_kernel=smooth_kernel,
        preserve_low=preserve_low,
        preserve_high=preserve_high,
    )

    return prob_refined, aux