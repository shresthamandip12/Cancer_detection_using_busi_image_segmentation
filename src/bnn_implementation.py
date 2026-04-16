import copy
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class AttentionGate(nn.Module):
    def __init__(self, g_channels, x_channels, inter_channels):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(g_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(x_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p=0.0):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_channels, out_channels, dropout_p)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class UpAttentionBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, dropout_p=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.att = AttentionGate(out_channels, skip_channels, max(out_channels // 2, 16))
        self.conv = ConvBlock(out_channels + skip_channels, out_channels, dropout_p)

    def forward(self, x, skip):
        x = self.up(x)

        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)

        if diff_y != 0 or diff_x != 0:
            x = F.pad(
                x,
                [
                    diff_x // 2,
                    diff_x - diff_x // 2,
                    diff_y // 2,
                    diff_y - diff_y // 2,
                ],
            )

        skip = self.att(x, skip)
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x


class MCDropoutUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=32, dropout_p=0.15):
        super().__init__()
        self.dropout_p = dropout_p

        self.enc1 = ConvBlock(in_channels, base_channels, dropout_p=dropout_p)
        self.enc2 = DownBlock(base_channels, base_channels * 2, dropout_p=dropout_p)
        self.enc3 = DownBlock(base_channels * 2, base_channels * 4, dropout_p=dropout_p)
        self.enc4 = DownBlock(base_channels * 4, base_channels * 8, dropout_p=dropout_p)

        self.bottleneck = DownBlock(base_channels * 8, base_channels * 16, dropout_p=dropout_p)

        self.dec4 = UpAttentionBlock(base_channels * 16, base_channels * 8, base_channels * 8, dropout_p=dropout_p)
        self.dec3 = UpAttentionBlock(base_channels * 8, base_channels * 4, base_channels * 4, dropout_p=dropout_p)
        self.dec2 = UpAttentionBlock(base_channels * 4, base_channels * 2, base_channels * 2, dropout_p=dropout_p)
        self.dec1 = UpAttentionBlock(base_channels * 2, base_channels, base_channels, dropout_p=dropout_p)

        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        b = self.bottleneck(s4)

        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        logits = self.out_conv(d1)
        return logits


class MCDropoutAttentionUNet(MCDropoutUNet):
    def __init__(self, in_channels=1, out_channels=1, base_channels=32, dropout_p=0.15):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            dropout_p=dropout_p,
        )


class CombinedSegBoundaryLoss(nn.Module):
    def __init__(
        self,
        boundary_weight=0.12,
        spatial_weight=0.05,
        fp_weight=0.08,
        uncertainty_low=0.10,
        uncertainty_high=0.35,
        dilation_kernel=15,
        border_width=12,
    ):
        super().__init__()
        self.boundary_weight = boundary_weight
        self.spatial_weight = spatial_weight
        self.fp_weight = fp_weight
        self.uncertainty_low = uncertainty_low
        self.uncertainty_high = uncertainty_high
        self.dilation_kernel = dilation_kernel
        self.border_width = border_width

    def soft_dice_loss(self, probs, targets):
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        return 1.0 - dice.mean()

    def boundary_map(self, x):
        grad_x = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        grad_y = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])

        grad_x = F.pad(grad_x, (0, 1, 0, 0))
        grad_y = F.pad(grad_y, (0, 0, 0, 1))

        edge = grad_x + grad_y
        edge = torch.clamp(edge, 0.0, 1.0)
        return edge

    def dilate_mask(self, mask):
        k = int(self.dilation_kernel)
        if k % 2 == 0:
            k += 1
        pad = k // 2
        return F.max_pool2d(mask, kernel_size=k, stride=1, padding=pad)

    def border_mask(self, targets):
        b, c, h, w = targets.shape
        device = targets.device
        border = torch.zeros((b, c, h, w), device=device, dtype=targets.dtype)

        bw = min(self.border_width, h // 2, w // 2)
        if bw > 0:
            border[:, :, :bw, :] = 1.0
            border[:, :, h - bw:, :] = 1.0
            border[:, :, :, :bw] = 1.0
            border[:, :, :, w - bw:] = 1.0

        return border

    def forward(self, logits, targets, epoch_ratio=1.0):
        probs = torch.sigmoid(logits)

        bce_loss = F.binary_cross_entropy_with_logits(logits, targets)
        dice_loss = self.soft_dice_loss(probs, targets)
        seg_loss = 0.5 * bce_loss + 0.5 * dice_loss

        gt_edges = self.boundary_map(targets)
        pred_edges = self.boundary_map(probs)
        boundary_loss = F.l1_loss(pred_edges, gt_edges)

        uncertainty = probs * (1.0 - probs)
        uncertainty_gate = (
            (uncertainty >= self.uncertainty_low) &
            (uncertainty <= self.uncertainty_high)
        ).float()

        combined_edges = torch.max(gt_edges, pred_edges.detach())
        spatial_gate = combined_edges * uncertainty_gate
        spatial_loss = (spatial_gate * torch.abs(probs - targets)).sum() / (spatial_gate.sum() + 1e-6)

        gt_dilated = self.dilate_mask(targets)
        outside_gt = 1.0 - gt_dilated

        border = self.border_mask(targets)
        fp_map = outside_gt * (1.0 + 1.5 * border)

        fp_loss = (fp_map * (probs ** 2)).sum() / (fp_map.sum() + 1e-6)

        spatial_alpha = self.spatial_weight * float(epoch_ratio)
        fp_alpha = self.fp_weight * float(epoch_ratio)

        total_loss = (
            seg_loss
            + self.boundary_weight * boundary_loss
            + spatial_alpha * spatial_loss
            + fp_alpha * fp_loss
        )

        parts = {
            "total": float(total_loss.detach().cpu()),
            "seg": float(seg_loss.detach().cpu()),
            "boundary": float(boundary_loss.detach().cpu()),
            "spatial": float(spatial_loss.detach().cpu()),
            "fp": float(fp_loss.detach().cpu()),
        }

        return total_loss, parts


class BNNTrainer:
    def __init__(
        self,
        model,
        device,
        lr=1e-4,
        weight_decay=1e-5,
        save_path="best_bnn_segmentation.pth",
    ):
        self.model = model.to(device)
        self.device = device
        self.save_path = save_path

        self.criterion = CombinedSegBoundaryLoss(
            boundary_weight=0.12,
            spatial_weight=0.05,
            fp_weight=0.08,
            uncertainty_low=0.10,
            uncertainty_high=0.35,
            dilation_kernel=15,
            border_width=12,
        )

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
        )

        self.best_val_dice = -1.0
        self.best_threshold = 0.50
        self.best_state_dict = None

    def dice_score_from_probs(self, probs, masks, threshold=0.5):
        preds = (probs >= threshold).float()
        intersection = (preds * masks).sum(dim=(2, 3))
        union = preds.sum(dim=(2, 3)) + masks.sum(dim=(2, 3))
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        return dice.mean().item()

    @torch.no_grad()
    def find_best_threshold(self, loader):
        self.model.eval()
        thresholds = np.arange(0.30, 0.71, 0.05, dtype=np.float32)

        all_probs = []
        all_masks = []

        for images, masks in loader:
            images = images.to(self.device, dtype=torch.float32)
            masks = masks.to(self.device, dtype=torch.float32)

            logits = self.model(images)
            probs = torch.sigmoid(logits)

            all_probs.append(probs.detach().cpu())
            all_masks.append(masks.detach().cpu())

        if len(all_probs) == 0:
            return 0.50, 0.0

        all_probs = torch.cat(all_probs, dim=0)
        all_masks = torch.cat(all_masks, dim=0)

        best_thr = 0.50
        best_dice = -1.0

        for thr in thresholds:
            dice = self.dice_score_from_probs(all_probs, all_masks, threshold=float(thr))
            if dice > best_dice:
                best_dice = dice
                best_thr = float(thr)

        return best_thr, best_dice

    def train_one_epoch(self, loader, epoch, total_epochs):
        self.model.train()

        running_total = 0.0
        running_seg = 0.0
        running_boundary = 0.0
        running_spatial = 0.0
        running_fp = 0.0
        running_dice = 0.0

        epoch_ratio = min(1.0, float(epoch + 1) / max(1, total_epochs // 2))

        pbar = tqdm(loader, desc=f"Train Epoch {epoch+1}/{total_epochs}")

        for images, masks in pbar:
            images = images.to(self.device, dtype=torch.float32)
            masks = masks.to(self.device, dtype=torch.float32)

            self.optimizer.zero_grad()

            logits = self.model(images)
            loss, parts = self.criterion(logits, masks, epoch_ratio=epoch_ratio)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            probs = torch.sigmoid(logits)
            batch_dice = self.dice_score_from_probs(probs, masks, threshold=0.5)

            running_total += parts["total"]
            running_seg += parts["seg"]
            running_boundary += parts["boundary"]
            running_spatial += parts["spatial"]
            running_fp += parts["fp"]
            running_dice += batch_dice

            n = max(1, pbar.n + 1)
            pbar.set_postfix(
                loss=f"{running_total / n:.4f}",
                dice=f"{running_dice / n:.4f}",
                seg=f"{running_seg / n:.4f}",
                bnd=f"{running_boundary / n:.4f}",
                sp=f"{running_spatial / n:.4f}",
                fp=f"{running_fp / n:.4f}",
            )

        n_batches = max(len(loader), 1)
        return {
            "loss": running_total / n_batches,
            "dice": running_dice / n_batches,
            "seg": running_seg / n_batches,
            "boundary": running_boundary / n_batches,
            "spatial": running_spatial / n_batches,
            "fp": running_fp / n_batches,
        }

    @torch.no_grad()
    def validate_one_epoch(self, loader, epoch, total_epochs):
        self.model.eval()

        running_total = 0.0
        running_seg = 0.0
        running_boundary = 0.0
        running_spatial = 0.0
        running_fp = 0.0
        running_dice = 0.0

        epoch_ratio = min(1.0, float(epoch + 1) / max(1, total_epochs // 2))

        pbar = tqdm(loader, desc=f"Val   Epoch {epoch+1}/{total_epochs}")

        for images, masks in pbar:
            images = images.to(self.device, dtype=torch.float32)
            masks = masks.to(self.device, dtype=torch.float32)

            logits = self.model(images)
            loss, parts = self.criterion(logits, masks, epoch_ratio=epoch_ratio)

            probs = torch.sigmoid(logits)
            batch_dice = self.dice_score_from_probs(probs, masks, threshold=0.5)

            running_total += parts["total"]
            running_seg += parts["seg"]
            running_boundary += parts["boundary"]
            running_spatial += parts["spatial"]
            running_fp += parts["fp"]
            running_dice += batch_dice

            n = max(1, pbar.n + 1)
            pbar.set_postfix(
                loss=f"{running_total / n:.4f}",
                dice=f"{running_dice / n:.4f}",
                seg=f"{running_seg / n:.4f}",
                bnd=f"{running_boundary / n:.4f}",
                sp=f"{running_spatial / n:.4f}",
                fp=f"{running_fp / n:.4f}",
            )

        n_batches = max(len(loader), 1)
        return {
            "loss": running_total / n_batches,
            "dice": running_dice / n_batches,
            "seg": running_seg / n_batches,
            "boundary": running_boundary / n_batches,
            "spatial": running_spatial / n_batches,
            "fp": running_fp / n_batches,
        }

    def train_segmentation(self, train_loader, val_loader, epochs=40, patience=20):
        history = {
            "train_loss": [],
            "train_dice": [],
            "val_loss": [],
            "val_dice": [],
            "val_best_threshold": [],
            "val_best_threshold_dice": [],
        }

        wait = 0

        for epoch in range(epochs):
            train_metrics = self.train_one_epoch(train_loader, epoch, epochs)
            val_metrics = self.validate_one_epoch(val_loader, epoch, epochs)
            val_best_threshold, val_best_threshold_dice = self.find_best_threshold(val_loader)

            history["train_loss"].append(train_metrics["loss"])
            history["train_dice"].append(train_metrics["dice"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_dice"].append(val_metrics["dice"])
            history["val_best_threshold"].append(val_best_threshold)
            history["val_best_threshold_dice"].append(val_best_threshold_dice)

            print(
                f"\nEpoch {epoch+1}/{epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Train Dice: {train_metrics['dice']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Dice@0.50: {val_metrics['dice']:.4f} | "
                f"Val Best Thr: {val_best_threshold:.2f} | "
                f"Val Best Dice: {val_best_threshold_dice:.4f}"
            )

            self.scheduler.step(val_best_threshold_dice)

            if val_best_threshold_dice > self.best_val_dice:
                self.best_val_dice = val_best_threshold_dice
                self.best_threshold = float(val_best_threshold)
                self.best_state_dict = copy.deepcopy(self.model.state_dict())

                checkpoint = {
                    "model_state_dict": self.best_state_dict,
                    "best_threshold": self.best_threshold,
                    "best_val_dice": self.best_val_dice,
                }
                torch.save(checkpoint, self.save_path)
                print(f"Saved best model to {self.save_path}")
                wait = 0
            else:
                wait += 1
                print(f"No improvement. Patience: {wait}/{patience}")

            if wait >= patience:
                print("Early stopping triggered.")
                break

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

        self.model.best_threshold = self.best_threshold
        return history


def enable_dropout_in_eval(model):
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


@torch.no_grad()
def mc_dropout_predict(model, x, mc_passes=10):
    model.eval()
    enable_dropout_in_eval(model)

    preds = []
    for _ in range(mc_passes):
        logits = model(x)
        probs = torch.sigmoid(logits)
        preds.append(probs)

    preds = torch.stack(preds, dim=0)
    mean_prob = preds.mean(dim=0)
    var_prob = preds.var(dim=0)

    return mean_prob, var_prob


def train_segmentation(
    train_loader,
    val_loader,
    epochs=150,
    model_path="best_bnn_segmentation.pth",
    dropout_p=0.2,
    learning_rate=1e-4,
    weight_decay=1e-5,
    patience=20,
    seed=42,
):
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MCDropoutAttentionUNet(dropout_p=dropout_p).to(device)

    trainer = BNNTrainer(
        model=model,
        device=device,
        lr=learning_rate,
        weight_decay=weight_decay,
        save_path=model_path,
    )

    trainer.train_segmentation(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        patience=patience,
    )

    model.best_threshold = trainer.best_threshold
    return model