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
    grad_x = torch.abs(mask[:, :, :, 1:] - mask[:, :, :, :-1])
    grad_y = torch.abs(mask[:, :, 1:, :] - mask[:, :, :-1, :])

    edge_x = F.pad(grad_x, (0, 1, 0, 0))
    edge_y = F.pad(grad_y, (0, 0, 0, 1))

    edges = (edge_x + edge_y).clamp(0.0, 1.0)
    edges = F.max_pool2d(edges, kernel_size=3, stride=1, padding=1)
    return edges.clamp(0.0, 1.0)


def batch_center_of_mass(x):
    b, _, h, w = x.shape
    device = x.device

    y_coords = torch.linspace(0.0, 1.0, steps=h, device=device).view(1, 1, h, 1)
    x_coords = torch.linspace(0.0, 1.0, steps=w, device=device).view(1, 1, 1, w)

    mass = x.sum(dim=(2, 3), keepdim=True) + EPS
    y_com = (x * y_coords).sum(dim=(2, 3), keepdim=True) / mass
    x_com = (x * x_coords).sum(dim=(2, 3), keepdim=True) / mass

    return torch.cat([y_com, x_com], dim=1).view(b, 2)


def make_center_heatmap_from_mask(mask, sigma=0.08):
    b, _, h, w = mask.shape
    device = mask.device

    yy = torch.linspace(0.0, 1.0, steps=h, device=device).view(1, 1, h, 1)
    xx = torch.linspace(0.0, 1.0, steps=w, device=device).view(1, 1, 1, w)

    centers = batch_center_of_mass(mask)
    out = torch.zeros_like(mask)

    for i in range(b):
        if mask[i].sum() <= 0:
            continue
        cy = centers[i, 0]
        cx = centers[i, 1]
        g = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma))
        out[i:i+1] = g

    out = out / (out.amax(dim=(2, 3), keepdim=True) + EPS)
    return out.clamp(0.0, 1.0)


def second_moment(x):
    b, _, h, w = x.shape
    device = x.device

    y_coords = torch.linspace(0.0, 1.0, steps=h, device=device).view(1, 1, h, 1)
    x_coords = torch.linspace(0.0, 1.0, steps=w, device=device).view(1, 1, 1, w)

    com = batch_center_of_mass(x)
    cy = com[:, 0].view(b, 1, 1, 1)
    cx = com[:, 1].view(b, 1, 1, 1)

    dist2 = (y_coords - cy) ** 2 + (x_coords - cx) ** 2
    mass = x.sum(dim=(2, 3), keepdim=True) + EPS
    mom = (x * dist2).sum(dim=(2, 3), keepdim=True) / mass
    return mom.view(b)


# =========================================================
# BOX / CROP UTILITIES
# =========================================================
def mask_to_box(mask_2d, min_size=64, margin=12):
    h, w = mask_2d.shape
    ys, xs = torch.where(mask_2d > 0.5)

    if len(ys) == 0:
        cy = h // 2
        cx = w // 2
        half = min_size // 2
        y1 = max(0, cy - half)
        y2 = min(h, cy + half)
        x1 = max(0, cx - half)
        x2 = min(w, cx + half)
        return y1, y2, x1, x2

    y1 = max(0, int(ys.min().item()) - margin)
    y2 = min(h, int(ys.max().item()) + margin + 1)
    x1 = max(0, int(xs.min().item()) - margin)
    x2 = min(w, int(xs.max().item()) + margin + 1)

    box_h = y2 - y1
    box_w = x2 - x1

    if box_h < min_size:
        extra = (min_size - box_h) // 2 + 1
        y1 = max(0, y1 - extra)
        y2 = min(h, y2 + extra)

    if box_w < min_size:
        extra = (min_size - box_w) // 2 + 1
        x1 = max(0, x1 - extra)
        x2 = min(w, x2 + extra)

    return y1, y2, x1, x2


def heatmap_to_box(prob_2d, heat_2d, threshold=0.35, min_size=64, margin=12):
    h, w = prob_2d.shape
    fg = prob_2d > threshold

    if fg.sum() > 0:
        return mask_to_box(fg.float(), min_size=min_size, margin=margin)

    flat_idx = torch.argmax(heat_2d.view(-1)).item()
    cy = flat_idx // w
    cx = flat_idx % w
    half = min_size // 2

    y1 = max(0, cy - half)
    y2 = min(h, cy + half)
    x1 = max(0, cx - half)
    x2 = min(w, cx + half)
    return y1, y2, x1, x2


def crop_batch_with_boxes(x, boxes, out_size=160):
    crops = []
    for i, (y1, y2, x1, x2) in enumerate(boxes):
        crop = x[i:i+1, :, y1:y2, x1:x2]
        crop = F.interpolate(
            crop,
            size=(out_size, out_size),
            mode="bilinear",
            align_corners=False,
        )
        crops.append(crop)
    return torch.cat(crops, dim=0)


def paste_refined_probs(base_prob, refine_prob_crop, boxes):
    out = base_prob.clone()

    for i, (y1, y2, x1, x2) in enumerate(boxes):
        resized = F.interpolate(
            refine_prob_crop[i:i+1],
            size=(y2 - y1, x2 - x1),
            mode="bilinear",
            align_corners=False,
        )
        out[i:i+1, :, y1:y2, x1:x2] = 0.7 * resized + 0.3 * out[i:i+1, :, y1:y2, x1:x2]

    return out.clamp(0.0, 1.0)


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


class CenterHeatmapLoss(nn.Module):
    def forward(self, center_logits, target_center_heatmap):
        return F.binary_cross_entropy_with_logits(center_logits, target_center_heatmap)


class CenterOfMassLoss(nn.Module):
    def forward(self, probs, targets):
        losses = []
        pred_com = batch_center_of_mass(probs)
        tgt_com = batch_center_of_mass(targets)

        for i in range(probs.size(0)):
            if targets[i].sum() <= 0:
                continue
            losses.append(F.l1_loss(pred_com[i], tgt_com[i]))

        if len(losses) == 0:
            return probs.new_tensor(0.0)
        return torch.stack(losses).mean()


class CompactnessLoss(nn.Module):
    def forward(self, probs, targets):
        losses = []

        pred_m2 = second_moment(probs)
        tgt_m2 = second_moment(targets)

        for i in range(probs.size(0)):
            if targets[i].sum() <= 0:
                continue
            losses.append(F.l1_loss(pred_m2[i], tgt_m2[i]))

        if len(losses) == 0:
            return probs.new_tensor(0.0)
        return torch.stack(losses).mean()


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
                setattr(module, name, nn.Sequential(child, nn.Dropout2d(p=self.dropout_p)))

    def forward(self, x):
        return self.model(x)


class SpatialROIRefineBNN(nn.Module):
    def __init__(self, encoder_name="resnet34", dropout_p=0.2):
        super().__init__()
        self.coarse_net = BayesianUNet(encoder_name=encoder_name, in_channels=1, classes=1, dropout_p=dropout_p)
        self.refine_net = BayesianUNet(encoder_name=encoder_name, in_channels=1, classes=1, dropout_p=dropout_p)

        self.center_head = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_p),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward_coarse(self, x):
        coarse_logits = self.coarse_net(x)
        coarse_prob = torch.sigmoid(coarse_logits)
        center_logits = self.center_head(coarse_prob)
        return coarse_logits, center_logits

    def forward_refine(self, crop_x):
        return self.refine_net(crop_x)


def enable_dropout(model):
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


# =========================================================
# BASELINE SAMPLER ONLY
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
    model = SpatialROIRefineBNN(
        encoder_name=encoder_name,
        dropout_p=dropout_p,
    ).to(device)
    return model


def compute_gt_boxes(targets, min_size=96, margin=16):
    boxes = []
    for i in range(targets.size(0)):
        box = mask_to_box(targets[i, 0], min_size=min_size, margin=margin)
        boxes.append(box)
    return boxes


def compute_pred_boxes_from_coarse(coarse_prob, center_logits, min_size=96, margin=16):
    boxes = []
    center_prob = torch.sigmoid(center_logits)

    for i in range(coarse_prob.size(0)):
        box = heatmap_to_box(
            coarse_prob[i, 0],
            center_prob[i, 0],
            threshold=0.35,
            min_size=min_size,
            margin=margin,
        )
        boxes.append(box)
    return boxes


def train_segmentation(
    model,
    train_loader,
    val_loader,
    device,
    epochs=150,
    lr=1e-4,
    save_path="saved_models/image_segmentation.pth",
    early_stopping_patience=10,
    roi_crop_size=160,
):
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    seg_loss_fn = SegmentationLoss(pos_weight=5.0, focal_alpha=0.8, focal_gamma=2.0)
    boundary_loss_fn = BoundaryLoss(uncertainty_boost=2.0)
    center_heatmap_loss_fn = CenterHeatmapLoss()
    com_loss_fn = CenterOfMassLoss()
    compactness_loss_fn = CompactnessLoss()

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

            coarse_logits, center_logits = model.forward_coarse(images)
            coarse_prob = torch.sigmoid(coarse_logits)

            coarse_seg_loss, _ = seg_loss_fn(coarse_logits, masks)
            coarse_boundary = boundary_loss_fn(coarse_prob, masks)

            center_target = make_center_heatmap_from_mask(masks, sigma=0.08)
            center_heat_loss = center_heatmap_loss_fn(center_logits, center_target)

            com_loss = com_loss_fn(coarse_prob, masks)
            compact_loss = compactness_loss_fn(coarse_prob, masks)

            gt_boxes = compute_gt_boxes(masks, min_size=96, margin=16)
            crop_images = crop_batch_with_boxes(images, gt_boxes, out_size=roi_crop_size)
            crop_masks = crop_batch_with_boxes(masks, gt_boxes, out_size=roi_crop_size)

            refine_logits = model.forward_refine(crop_images)
            refine_prob = torch.sigmoid(refine_logits)

            refine_seg_loss, _ = seg_loss_fn(refine_logits, crop_masks)
            refine_boundary = boundary_loss_fn(refine_prob, crop_masks)

            total_loss = (
                coarse_seg_loss
                + 0.10 * coarse_boundary
                + 0.15 * center_heat_loss
                + 0.10 * com_loss
                + 0.05 * compact_loss
                + 0.50 * refine_seg_loss
                + 0.05 * refine_boundary
            )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += total_loss.item()

            train_bar.set_postfix({
                "loss": f"{total_loss.item():.4f}",
                "coarse_seg": f"{coarse_seg_loss.item():.4f}",
                "refine_seg": f"{refine_seg_loss.item():.4f}",
                "center": f"{center_heat_loss.item():.4f}",
                "com": f"{com_loss.item():.4f}",
            })

        avg_train_loss = train_loss_sum / max(len(train_loader), 1)

        model.eval()
        val_loss_sum = 0.0

        val_bar = tqdm(val_loader, desc=f"Val   Epoch {epoch + 1}/{epochs}", leave=True)

        with torch.no_grad():
            for images, masks in val_bar:
                images = images.to(device, dtype=torch.float32)
                masks = masks.to(device, dtype=torch.float32)

                coarse_logits, center_logits = model.forward_coarse(images)
                coarse_prob = torch.sigmoid(coarse_logits)

                coarse_seg_loss, _ = seg_loss_fn(coarse_logits, masks)
                coarse_boundary = boundary_loss_fn(coarse_prob, masks)

                center_target = make_center_heatmap_from_mask(masks, sigma=0.08)
                center_heat_loss = center_heatmap_loss_fn(center_logits, center_target)

                com_loss = com_loss_fn(coarse_prob, masks)
                compact_loss = compactness_loss_fn(coarse_prob, masks)

                gt_boxes = compute_gt_boxes(masks, min_size=96, margin=16)
                crop_images = crop_batch_with_boxes(images, gt_boxes, out_size=roi_crop_size)
                crop_masks = crop_batch_with_boxes(masks, gt_boxes, out_size=roi_crop_size)

                refine_logits = model.forward_refine(crop_images)
                refine_prob = torch.sigmoid(refine_logits)

                refine_seg_loss, _ = seg_loss_fn(refine_logits, crop_masks)
                refine_boundary = boundary_loss_fn(refine_prob, crop_masks)

                total_loss = (
                    coarse_seg_loss
                    + 0.10 * coarse_boundary
                    + 0.15 * center_heat_loss
                    + 0.10 * com_loss
                    + 0.05 * compact_loss
                    + 0.50 * refine_seg_loss
                    + 0.05 * refine_boundary
                )

                val_loss_sum += total_loss.item()

                val_bar.set_postfix({
                    "loss": f"{total_loss.item():.4f}",
                    "coarse_seg": f"{coarse_seg_loss.item():.4f}",
                    "refine_seg": f"{refine_seg_loss.item():.4f}",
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


def mc_dropout_predict(model, images, mc_passes=10, roi_crop_size=160):
    model.eval()
    enable_dropout(model)

    probs_list = []

    with torch.no_grad():
        for _ in range(mc_passes):
            coarse_logits, center_logits = model.forward_coarse(images)
            coarse_prob = torch.sigmoid(coarse_logits)

            pred_boxes = compute_pred_boxes_from_coarse(
                coarse_prob,
                center_logits,
                min_size=96,
                margin=16,
            )

            crop_images = crop_batch_with_boxes(images, pred_boxes, out_size=roi_crop_size)
            refine_logits = model.forward_refine(crop_images)
            refine_prob_crop = torch.sigmoid(refine_logits)

            final_prob = paste_refined_probs(coarse_prob, refine_prob_crop, pred_boxes)
            probs_list.append(final_prob)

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


def load_model_weights(model, path, device):
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model