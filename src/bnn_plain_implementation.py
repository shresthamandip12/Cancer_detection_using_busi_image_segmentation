"""
bnn_plain_implementation.py

Bayesian/MC-Dropout version of cnn_plain_implementation.py.

Purpose:
    Fair comparison with cnn_plain_implementation:
    - Same U-Net backbone: ResNet34 encoder, 1-channel input, 1-class output
    - Same region losses: Dice + Focal + weighted BCE
    - Same customized entropy-guided boundary supervision
    - Difference: dropout layers are injected into the U-Net and kept active
      during MC-dropout inference to estimate uncertainty.

Use in main_paper_comparison_v2.py:
    {
        "base_model": "BNN + Entropy Boundary",
        "module_name": "bnn_plain_implementation",
        "checkpoint": MODEL_DIR / "bnn_seed_42.pth",
        "predict_type": "mc_dropout",
        "mc_passes": 10,
        "skip_spatial_calibration": True,  # recommended unless your scaler supports MC prediction
    }

If you want spatial calibration for BNN, use deterministic forward output for fitting/scaling,
but interpret calibration carefully because MC-dropout already produces averaged probabilities.
"""

import os
import copy
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler
from tqdm import tqdm

import segmentation_models_pytorch as smp


EPS = 1e-8


# =========================================================
# SEED
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# BASIC UTILITIES
# =========================================================
def compute_entropy_from_probs(probs):
    return -(
        probs * torch.log(probs + EPS) +
        (1.0 - probs) * torch.log(1.0 - probs + EPS)
    )


def min_max_normalize_per_sample(x):
    b = x.size(0)
    x_flat = x.view(b, -1)
    x_min = x_flat.min(dim=1)[0].view(b, 1, 1, 1)
    x_max = x_flat.max(dim=1)[0].view(b, 1, 1, 1)
    return (x - x_min) / (x_max - x_min + EPS)


def soft_boundary_map(mask):
    """
    Build a soft/thick boundary map from a binary mask using finite differences.
    This matches the customized entropy-guided boundary supervision used in the CNN.
    """
    grad_x = torch.abs(mask[:, :, :, 1:] - mask[:, :, :, :-1])
    grad_y = torch.abs(mask[:, :, 1:, :] - mask[:, :, :-1, :])

    edge_x = F.pad(grad_x, (0, 1, 0, 0))
    edge_y = F.pad(grad_y, (0, 0, 0, 1))

    edges = (edge_x + edge_y).clamp(0.0, 1.0)
    edges = F.max_pool2d(edges, kernel_size=3, stride=1, padding=1)
    return edges.clamp(0.0, 1.0)


# =========================================================
# LOSSES
# =========================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal_weight = self.alpha * (1.0 - pt).pow(self.gamma)
        return (focal_weight * bce).mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class BoundaryLoss(nn.Module):
    """
    Customized entropy-guided boundary loss.

    Weight:
        W(x) = 1 + uncertainty_boost * H_norm(p(x)) * B_gt(x)

    This gives stronger supervision to uncertain pixels that lie on the
    ground-truth lesion boundary.
    """
    def __init__(self, uncertainty_boost=2.0):
        super().__init__()
        self.uncertainty_boost = uncertainty_boost

    def forward(self, probs, targets):
        entropy = compute_entropy_from_probs(probs)
        entropy_norm = min_max_normalize_per_sample(entropy)
        boundary_map = soft_boundary_map(targets)

        pred_grad_x = torch.abs(probs[:, :, :, 1:] - probs[:, :, :, :-1])
        pred_grad_y = torch.abs(probs[:, :, 1:, :] - probs[:, :, :-1, :])

        pred_edges = F.pad(pred_grad_x, (0, 1, 0, 0)) + F.pad(pred_grad_y, (0, 0, 0, 1))
        pred_edges = pred_edges.clamp(0.0, 1.0)

        weight = 1.0 + self.uncertainty_boost * (entropy_norm * boundary_map)

        bce = F.binary_cross_entropy(pred_edges, boundary_map, reduction="none")
        return (bce * weight).mean()


class SegmentationLoss(nn.Module):
    def __init__(self, pos_weight=5.0, focal_alpha=0.8, focal_gamma=2.0):
        super().__init__()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.pos_weight_value = pos_weight

    def forward(self, logits, targets):
        pos_weight = torch.tensor([self.pos_weight_value], device=logits.device)
        wbce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
        dice = self.dice_loss(logits, targets)
        focal = self.focal_loss(logits, targets)
        total = dice + focal + wbce
        return total, {
            "dice": float(dice.item()),
            "focal": float(focal.item()),
            "wbce": float(wbce.item()),
            "seg": float(total.item()),
        }


# =========================================================
# MODEL
# =========================================================
class BayesianUNet(nn.Module):
    """
    MC-dropout U-Net.

    This keeps the same SMP U-Net architecture used by cnn_plain_implementation,
    but injects Dropout2d after ReLU layers. During training dropout is naturally
    active. During MC inference, dropout is manually enabled while the model is
    otherwise in eval mode.
    """
    def __init__(
        self,
        encoder_name="resnet34",
        in_channels=1,
        classes=1,
        dropout_p=0.2,
        encoder_weights="imagenet",
    ):
        super().__init__()

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None,
        )

        self.dropout_p = dropout_p
        self._inject_dropout(self.model)

    def _inject_dropout(self, module):
        for name, child in list(module.named_children()):
            if len(list(child.children())) > 0:
                self._inject_dropout(child)

            # Replace ReLU with ReLU + Dropout2d.
            # This preserves the checkpoint key pattern under "model.encoder..."
            # because dropout has no trainable parameters.
            if isinstance(child, nn.ReLU):
                setattr(module, name, nn.Sequential(child, nn.Dropout2d(p=self.dropout_p)))

    def forward(self, x):
        return self.model(x)


def enable_dropout(model):
    """
    Keep dropout active during inference for MC-dropout uncertainty estimation.
    BatchNorm remains in eval mode because we call model.eval() first.
    """
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


# =========================================================
# SAMPLER
# =========================================================
def create_weighted_sampler(dataset):
    sample_weights = []

    for i in range(len(dataset)):
        _, mask = dataset[i]
        fg_ratio = mask.float().mean().item() * 100.0

        weight = 1.0
        if 0.0 < fg_ratio < 1.0:
            weight += 0.5
        elif 1.0 <= fg_ratio < 3.0:
            weight += 0.25

        sample_weights.append(weight)

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# =========================================================
# BUILD / TRAIN / INFERENCE
# =========================================================
def build_model(device, encoder_name="resnet34", dropout_p=0.2):
    """
    IMPORTANT:
    This default builder returns BayesianUNet, not SpatialROIRefineBNN.
    It is designed to match checkpoints with keys like:
        model.encoder...
        model.decoder...
        model.segmentation_head...
    """
    model = BayesianUNet(
        encoder_name=encoder_name,
        in_channels=1,
        classes=1,
        dropout_p=dropout_p,
    ).to(device)
    return model


def train_segmentation(
    model,
    train_loader,
    val_loader,
    device,
    epochs=150,
    lr=1e-4,
    save_path="saved_models/bnn_plain_entropy_boundary_seed_42.pth",
    early_stopping_patience=10,
):
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    seg_loss_fn = SegmentationLoss(pos_weight=5.0, focal_alpha=0.8, focal_gamma=2.0)
    boundary_loss_fn = BoundaryLoss(uncertainty_boost=2.0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6
    )

    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    no_improve_epochs = 0

    train_history = []
    val_history = []

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs} started")

        model.train()
        train_loss_sum = 0.0

        train_bar = tqdm(train_loader, desc=f"Train Epoch {epoch + 1}/{epochs}", leave=True)

        for images, masks in train_bar:
            images = images.to(device, dtype=torch.float32)
            masks = masks.to(device, dtype=torch.float32)

            optimizer.zero_grad()

            logits = model(images)
            probs = torch.sigmoid(logits)

            seg_loss, _ = seg_loss_fn(logits, masks)
            boundary_loss = boundary_loss_fn(probs, masks)

            total_loss = seg_loss + 0.10 * boundary_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += total_loss.item()

            train_bar.set_postfix({
                "loss": f"{total_loss.item():.4f}",
                "seg": f"{seg_loss.item():.4f}",
                "boundary": f"{boundary_loss.item():.4f}",
            })

        avg_train_loss = train_loss_sum / max(len(train_loader), 1)

        model.eval()
        val_loss_sum = 0.0

        val_bar = tqdm(val_loader, desc=f"Val   Epoch {epoch + 1}/{epochs}", leave=True)

        with torch.no_grad():
            for images, masks in val_bar:
                images = images.to(device, dtype=torch.float32)
                masks = masks.to(device, dtype=torch.float32)

                logits = model(images)
                probs = torch.sigmoid(logits)

                seg_loss, _ = seg_loss_fn(logits, masks)
                boundary_loss = boundary_loss_fn(probs, masks)

                total_loss = seg_loss + 0.10 * boundary_loss
                val_loss_sum += total_loss.item()

                val_bar.set_postfix({
                    "loss": f"{total_loss.item():.4f}",
                    "seg": f"{seg_loss.item():.4f}",
                    "boundary": f"{boundary_loss.item():.4f}",
                })

        avg_val_loss = val_loss_sum / max(len(val_loader), 1)
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        train_history.append(avg_train_loss)
        val_history.append(avg_val_loss)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        if avg_val_loss < best_val_loss - 1e-5:
            best_val_loss = avg_val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), save_path)
            no_improve_epochs = 0
            print(f"Saved best model to: {save_path}")
        else:
            no_improve_epochs += 1
            print(f"No improvement for {no_improve_epochs} consecutive epoch(s)")

        if no_improve_epochs >= early_stopping_patience:
            print(f"Early stopping triggered after {epoch + 1} epochs")
            break

    model.load_state_dict(best_model_wts)
    return model, train_history, val_history


def deterministic_predict(model, images):
    """
    Deterministic prediction used when you want BNN architecture but no MC sampling.
    """
    model.eval()

    with torch.no_grad():
        logits = model(images)
        final_prob = torch.sigmoid(logits)

        predictive_entropy = compute_entropy_from_probs(final_prob)
        var_map = torch.zeros_like(final_prob)
        mutual_info = torch.zeros_like(final_prob)

    return final_prob, var_map, predictive_entropy, mutual_info


def mc_dropout_predict(model, images, mc_passes=10):
    """
    MC-dropout prediction.

    Returns:
        mean_prob: averaged probability map
        var_map: pixel-wise variance across stochastic passes
        predictive_entropy: entropy of averaged probability
        mutual_info: epistemic uncertainty proxy
    """
    model.eval()
    enable_dropout(model)

    probs_list = []

    with torch.no_grad():
        for _ in range(mc_passes):
            logits = model(images)
            probs = torch.sigmoid(logits)
            probs_list.append(probs)

    probs_stack = torch.stack(probs_list, dim=0)  # [T, B, 1, H, W]
    mean_prob = probs_stack.mean(dim=0)
    var_map = probs_stack.var(dim=0)

    expected_entropy = torch.mean(compute_entropy_from_probs(probs_stack), dim=0)
    predictive_entropy = compute_entropy_from_probs(mean_prob)

    mutual_info = predictive_entropy - expected_entropy
    mutual_info = torch.clamp(mutual_info, min=0.0)

    return mean_prob, var_map, predictive_entropy, mutual_info


def load_model_weights(model, path, device):
    """
    Robust loader for checkpoints saved either as:
        torch.save(model.state_dict(), path)
    or:
        torch.save({"model_state_dict": model.state_dict()}, path)
    """
    checkpoint = torch.load(path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Remove common wrappers if present.
    cleaned = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        cleaned[nk] = v

    model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    return model
