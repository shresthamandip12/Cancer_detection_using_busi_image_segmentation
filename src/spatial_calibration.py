import os
import json
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


class SpatialTemperatureScaler(nn.Module):
    """
    3-zone spatial temperature scaling for binary segmentation.

    Zones:
        0 = outside/background
        1 = boundary band
        2 = lesion interior

    Temperatures are learned on a validation set and then reused at test time.
    """

    def __init__(
        self,
        init_t_outside: float = 1.0,
        init_t_boundary: float = 1.0,
        init_t_inside: float = 1.0,
        prob_threshold: float = 0.5,
        boundary_width: int = 2,
    ):
        super().__init__()

        self.log_t_outside = nn.Parameter(torch.log(torch.tensor(float(init_t_outside))))
        self.log_t_boundary = nn.Parameter(torch.log(torch.tensor(float(init_t_boundary))))
        self.log_t_inside = nn.Parameter(torch.log(torch.tensor(float(init_t_inside))))

        self.prob_threshold = prob_threshold
        self.boundary_width = boundary_width

    @property
    def t_outside(self) -> torch.Tensor:
        return torch.exp(self.log_t_outside)

    @property
    def t_boundary(self) -> torch.Tensor:
        return torch.exp(self.log_t_boundary)

    @property
    def t_inside(self) -> torch.Tensor:
        return torch.exp(self.log_t_inside)

    def _binary_from_probs(self, probs: torch.Tensor) -> torch.Tensor:
        return (probs >= self.prob_threshold).float()

    def _dilate(self, x: torch.Tensor, k: int) -> torch.Tensor:
        return F.max_pool2d(x, kernel_size=2 * k + 1, stride=1, padding=k)

    def _erode(self, x: torch.Tensor, k: int) -> torch.Tensor:
        # binary erosion via complement + maxpool
        return 1.0 - F.max_pool2d(1.0 - x, kernel_size=2 * k + 1, stride=1, padding=k)

    def build_zone_masks_from_probs(self, probs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build outside / boundary / inside masks from predicted probabilities.
        All outputs are [B,1,H,W] float masks in {0,1}.
        """
        pred_bin = self._binary_from_probs(probs)

        # interior = eroded lesion region
        inside = self._erode(pred_bin, self.boundary_width).clamp(0.0, 1.0)

        # boundary = lesion region minus interior, plus thin outer ring
        dilated = self._dilate(pred_bin, self.boundary_width).clamp(0.0, 1.0)
        boundary = (dilated - inside).clamp(0.0, 1.0)

        # outside = everything else
        outside = (1.0 - torch.clamp(inside + boundary, 0.0, 1.0)).clamp(0.0, 1.0)

        return outside, boundary, inside

    def build_temperature_map(self, probs: torch.Tensor) -> torch.Tensor:
        outside, boundary, inside = self.build_zone_masks_from_probs(probs)

        tmap = (
            outside * self.t_outside.clamp_min(1e-6)
            + boundary * self.t_boundary.clamp_min(1e-6)
            + inside * self.t_inside.clamp_min(1e-6)
        )
        return tmap.clamp_min(1e-6)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        tmap = self.build_temperature_map(probs)
        return logits / tmap

    def predict_proba_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        scaled_logits = self.forward(logits)
        return torch.sigmoid(scaled_logits)

    def fit(
        self,
        model: nn.Module,
        val_loader,
        device: str,
        max_iter: int = 100,
    ) -> Dict[str, float]:
        """
        Fit 3 temperatures on validation set using BCEWithLogitsLoss.
        """
        model.eval()
        self.to(device)

        all_logits = []
        all_targets = []

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, dtype=torch.float32)
                masks = masks.to(device, dtype=torch.float32)

                logits = model(images)
                all_logits.append(logits.detach())
                all_targets.append(masks.detach())

        if len(all_logits) == 0:
            raise ValueError("Validation loader is empty; cannot fit spatial temperature scaler.")

        logits_cat = torch.cat(all_logits, dim=0)
        targets_cat = torch.cat(all_targets, dim=0)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS(
            [self.log_t_outside, self.log_t_boundary, self.log_t_inside],
            lr=0.1,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            scaled_logits = self.forward(logits_cat)
            loss = criterion(scaled_logits, targets_cat)
            loss.backward()
            return loss

        before_loss = criterion(logits_cat, targets_cat).item()
        optimizer.step(closure)
        after_loss = criterion(self.forward(logits_cat), targets_cat).item()

        return {
            "t_outside": float(self.t_outside.detach().cpu().item()),
            "t_boundary": float(self.t_boundary.detach().cpu().item()),
            "t_inside": float(self.t_inside.detach().cpu().item()),
            "val_bce_before": float(before_loss),
            "val_bce_after": float(after_loss),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        payload = {
            "t_outside": float(self.t_outside.detach().cpu().item()),
            "t_boundary": float(self.t_boundary.detach().cpu().item()),
            "t_inside": float(self.t_inside.detach().cpu().item()),
            "prob_threshold": float(self.prob_threshold),
            "boundary_width": int(self.boundary_width),
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "SpatialTemperatureScaler":
        with open(path, "r") as f:
            payload = json.load(f)

        scaler = cls(
            init_t_outside=float(payload["t_outside"]),
            init_t_boundary=float(payload["t_boundary"]),
            init_t_inside=float(payload["t_inside"]),
            prob_threshold=float(payload["prob_threshold"]),
            boundary_width=int(payload["boundary_width"]),
        )
        scaler.to(device)
        return scaler


def deterministic_predict_spatially_calibrated(
    model: nn.Module,
    images: torch.Tensor,
    scaler: SpatialTemperatureScaler,
):
    """
    Same output style as your deterministic_predict:
    final_prob, var_map, predictive_entropy, mutual_info
    """
    model.eval()
    scaler.eval()

    with torch.no_grad():
        logits = model(images)
        final_prob = scaler.predict_proba_from_logits(logits)

        predictive_entropy = -(
            final_prob * torch.log(final_prob + EPS) +
            (1.0 - final_prob) * torch.log(1.0 - final_prob + EPS)
        )

        var_map = torch.zeros_like(final_prob)
        mutual_info = torch.zeros_like(final_prob)

    return final_prob, var_map, predictive_entropy, mutual_info


def fit_and_save_spatial_temperature(
    model: nn.Module,
    val_loader,
    device: str,
    save_path: str,
    prob_threshold: float = 0.5,
    boundary_width: int = 2,
    max_iter: int = 100,
):
    scaler = SpatialTemperatureScaler(
        prob_threshold=prob_threshold,
        boundary_width=boundary_width,
    )
    stats = scaler.fit(model=model, val_loader=val_loader, device=device, max_iter=max_iter)
    scaler.save(save_path)
    return stats