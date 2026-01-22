from scipy.ndimage import gaussian_filter
import numpy as np

def spatial_calibration_grf(prob_map, sigma=2.0):
    """
    Spatial Calibration using Gaussian Random Field (GRF) approximation.

    prob_map : predicted probability mask (0–1 float)
    sigma    : controls spatial correlation (higher = smoother)

    GRF idea:
    - Each pixel is correlated with neighbors based on distance
    - Gaussian kernel = GRF covariance function
    - Applying gaussian_filter performs GRF MAP estimation
    """

    # Ensure input is float
    prob_map = prob_map.astype(np.float32)


    calibrated = gaussian_filter(prob_map, sigma=sigma)

    calibrated = np.clip(calibrated, 0, 1)

    return calibrated
