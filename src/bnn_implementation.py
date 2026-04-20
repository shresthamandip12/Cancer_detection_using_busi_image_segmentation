import os
import copy
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from torch.utils.data import WeightedRandomSampler
from tqdm import tqdm


EPS = 1e-8


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    grad_x = torch.abs(mask[:, :, :, 1:] - mask[:, :, :, :-1])
    grad_y = torch.abs(mask[:, :, 1:, :] - mask[:, :, :-1, :])

    edge_x = F.pad(grad_x, (0, 1, 0, 0))
    edge_y = F.pad(grad_y, (0, 0, 0, 1))

    edges = (edge_x + edge_y).clamp(0.0, 1.0)
    edges = F.max_pool2d(edges, kernel_size=3, stride=1, padding=1)
    return edges.clamp(0.0, 1.0)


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


class UncertaintyGuidedBoundaryLoss(nn.Module):
    def __init__(self, uncertainty_boost=2.0):
        super().__init__()
        self.uncertainty_boost = uncertainty_boost

    def forward(self, probs, targets, uncertainty_map, boundary_map):
        pred_grad_x = torch.abs(probs[:, :, :, 1:] - probs[:, :, :, :-1])
        pred_grad_y = torch.abs(probs[:, :, 1:, :] - probs[:, :, :-1, :])

        pred_edges = F.pad(pred_grad_x, (0, 1, 0, 0)) + F.pad(pred_grad_y, (0, 0, 0, 1))
        pred_edges = pred_edges.clamp(0.0, 1.0)

        weight = 1.0 + self.uncertainty_boost * (uncertainty_map * boundary_map)

        bce = F.binary_cross_entropy(
            pred_edges,
            boundary_map,
            reduction="none",
        )

        weighted = bce * weight
        return weighted.mean()


class CombinedLoss(nn.Module):
    def __init__(
        self,
        pos_weight=5.0,
        focal_alpha=0.8,
        focal_gamma=2.0,
        boundary_weight=0.10,
        uncertainty_mix_alpha=0.80,
    ):
        super().__init__()

        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.boundary_loss = UncertaintyGuidedBoundaryLoss(
            uncertainty_boost=2.0,
        )

        self.boundary_weight = boundary_weight
        self.pos_weight_value = pos_weight
        self.uncertainty_mix_alpha = uncertainty_mix_alpha

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        pos_weight = torch.tensor([self.pos_weight_value], device=logits.device)
        weighted_bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight
        )

        dice = self.dice_loss(logits, targets)
        focal = self.focal_loss(logits, targets)

        entropy = compute_entropy_from_probs(probs)
        entropy_norm = min_max_normalize_per_sample(entropy)

        boundary_map = soft_boundary_map(targets)

        uncertainty_map = (
            self.uncertainty_mix_alpha * entropy_norm
            + (1.0 - self.uncertainty_mix_alpha) * boundary_map
        ).clamp(0.0, 1.0)

        boundary = self.boundary_loss(
            probs=probs,
            targets=targets,
            uncertainty_map=uncertainty_map,
            boundary_map=boundary_map,
        )

        seg_loss = dice + focal + weighted_bce

        total_loss = seg_loss + self.boundary_weight * boundary

        parts = {
            "seg": float(seg_loss.item()),
            "dice": float(dice.item()),
            "focal": float(focal.item()),
            "wbce": float(weighted_bce.item()),
            "boundary": float(boundary.item()),
            "total": float(total_loss.item()),
        }

        return total_loss, parts


class BayesianUNet(nn.Module):
    def __init__(self, encoder_name="resnet34", in_channels=1, classes=1, dropout_p=0.2):
        super().__init__()

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=classes,
            activation=None,
        )

        self.dropout_p = dropout_p
        self._inject_dropout(self.model)

    def _inject_dropout(self, module):
        for name, child in module.named_children():
            if len(list(child.children())) > 0:
                self._inject_dropout(child)

            if isinstance(child, nn.ReLU):
                setattr(
                    module,
                    name,
                    nn.Sequential(
                        child,
                        nn.Dropout2d(p=self.dropout_p)
                    )
                )

    def forward(self, x):
        return self.model(x)


def enable_dropout(model):
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


def mc_dropout_predict(model, images, mc_passes=10):
    model.eval()
    enable_dropout(model)

    probs_list = []
    with torch.no_grad():
        for _ in range(mc_passes):
            logits = model(images)
            probs = torch.sigmoid(logits)
            probs_list.append(probs)

    probs_stack = torch.stack(probs_list, dim=0)
    mean_prob = probs_stack.mean(dim=0)
    var_map = probs_stack.var(dim=0)

    expected_entropy = -torch.mean(
        probs_stack * torch.log(probs_stack + EPS) +
        (1.0 - probs_stack) * torch.log(1.0 - probs_stack + EPS),
        dim=0,
    )

    predictive_entropy = -(
        mean_prob * torch.log(mean_prob + EPS) +
        (1.0 - mean_prob) * torch.log(1.0 - mean_prob + EPS)
    )

    mutual_info = predictive_entropy - expected_entropy
    mutual_info = torch.clamp(mutual_info, min=0.0)

    return mean_prob, var_map, predictive_entropy, mutual_info


def create_weighted_sampler(dataset):
    sample_weights = []

    for i in range(len(dataset)):
        _, mask = dataset[i]
        fg_ratio = mask.float().mean().item()

        if fg_ratio == 0:
            weight = 1.0
        elif fg_ratio < 0.005:
            weight = 4.0
        elif fg_ratio < 0.01:
            weight = 5.0
        elif fg_ratio < 0.03:
            weight = 3.0
        else:
            weight = 2.0

        sample_weights.append(weight)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler


def build_model(device, encoder_name="resnet34", dropout_p=0.2):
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
    save_path="saved_models/image_segmentation.pth",
    early_stopping_patience=10,
):
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    criterion = CombinedLoss(
        pos_weight=5.0,
        focal_alpha=0.8,
        focal_gamma=2.0,
        boundary_weight=0.10,
        uncertainty_mix_alpha=0.80,
    )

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

        train_bar = tqdm(
            train_loader,
            desc=f"Train Epoch {epoch + 1}/{epochs}",
            leave=True
        )

        for images, masks in train_bar:
            images = images.to(device, dtype=torch.float32)
            masks = masks.to(device, dtype=torch.float32)

            optimizer.zero_grad()
            logits = model(images)
            loss, parts = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item()

            train_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "dice": f"{parts['dice']:.4f}",
                "boundary": f"{parts['boundary']:.4f}",
            })

        avg_train_loss = train_loss_sum / max(len(train_loader), 1)

        model.eval()
        val_loss_sum = 0.0

        val_bar = tqdm(
            val_loader,
            desc=f"Val   Epoch {epoch + 1}/{epochs}",
            leave=True
        )

        with torch.no_grad():
            for images, masks in val_bar:
                images = images.to(device, dtype=torch.float32)
                masks = masks.to(device, dtype=torch.float32)

                logits = model(images)
                loss, parts = criterion(logits, masks)
                val_loss_sum += loss.item()

                val_bar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "dice": f"{parts['dice']:.4f}",
                    "boundary": f"{parts['boundary']:.4f}",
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


def load_model_weights(model, path, device):
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model