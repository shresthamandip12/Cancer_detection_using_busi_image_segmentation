import os
import json
from typing import Dict, Tuple

import torch
import torch.nn as nn


EPS = 1e-8


class TemperatureScaler(nn.Module):
    """
    Global temperature scaling for binary segmentation logits.
    Learns a single scalar temperature on the validation set.
    """

    def __init__(self, init_temperature: float = 1.0):
        super().__init__()
        self.log_temperature = nn.Parameter(
            torch.log(torch.tensor(float(init_temperature), dtype=torch.float32))
        )

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp_min(1e-6)

    def predict_proba_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(logits))

    def fit(
        self,
        model: nn.Module,
        val_loader,
        device: str,
        max_iter: int = 100,
    ) -> Dict[str, float]:
        """
        Fit temperature on validation set using BCEWithLogitsLoss.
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
            raise ValueError("Validation loader is empty; cannot fit temperature scaler.")

        logits_cat = torch.cat(all_logits, dim=0)
        targets_cat = torch.cat(all_targets, dim=0)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS(
            [self.log_temperature],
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
            "temperature": float(self.temperature.detach().cpu().item()),
            "val_bce_before": float(before_loss),
            "val_bce_after": float(after_loss),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        payload = {
            "temperature": float(self.temperature.detach().cpu().item())
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "TemperatureScaler":
        with open(path, "r") as f:
            payload = json.load(f)
        scaler = cls(init_temperature=float(payload["temperature"]))
        scaler.to(device)
        return scaler


def deterministic_predict_temperature_scaled(
    model: nn.Module,
    images: torch.Tensor,
    scaler: TemperatureScaler,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Same output style as your deterministic_predict():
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


def fit_and_save_temperature(
    model: nn.Module,
    val_loader,
    device: str,
    save_path: str,
    max_iter: int = 100,
) -> Dict[str, float]:
    scaler = TemperatureScaler()
    stats = scaler.fit(model=model, val_loader=val_loader, device=device, max_iter=max_iter)
    scaler.save(save_path)
    return stats