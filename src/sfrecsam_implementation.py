"""
sfrecsam_implementation.py

Fair-comparison wrapper for SFRecSAM (ECCV 2024):
"Domesticating SAM for Breast Ultrasound Image Segmentation via Spatial-frequency
Fusion and Uncertainty Correction".

IMPORTANT HONEST NOTE
---------------------
This file does NOT pretend to re-create the paper from memory. It is designed to
load the authors' official SFRecSAM code from their repository and run it under
the same dataset split/evaluation pipeline as your model.

Why this is necessary:
- The paper model is SAM-based and uses custom ImageEncoderViT + SFF + DFC logic.
- A truly exact comparison requires the official SFRecSAM source files and a valid
  checkpoint/SAM initialization.
- The official GitHub currently exposes core modules; this wrapper also patches a
  small common.py dependency if it is missing.

Expected folder after cloning:
    external/SFRecSAM/model/segment_anything_sfrecsam/
        image_encoder.py
        mask_decoder.py
        prompt_encoder.py
        sfrecsam.py

Run example:
    python main_sfrecsam_customized.py
"""

import os
import sys
import copy
import random
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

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
# LOSSES
# =========================================================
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


class SFRecSAMLoss(nn.Module):
    def __init__(self, pos_weight=5.0):
        super().__init__()
        self.dice = DiceLoss()
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
        pw = torch.tensor([self.pos_weight], device=logits.device)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
        dice = self.dice(logits, targets)
        loss = bce + dice
        return loss, {"bce": float(bce.item()), "dice_loss": float(dice.item()), "loss": float(loss.item())}


# =========================================================
# PATCH MISSING COMMON.PY FOR AUTHORS' REPO IF NEEDED
# =========================================================
def _write_common_py_if_missing(sfrecsam_repo: str):
    common_path = Path(sfrecsam_repo) / "model" / "segment_anything_sfrecsam" / "common.py"
    common_path.parent.mkdir(parents=True, exist_ok=True)

    if common_path.exists():
        return

    code = r'''
import torch
from torch import nn
from torch.nn import functional as F

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x

class MLPBlock(nn.Module):
    def __init__(self, embedding_dim: int, mlp_dim: int, act=nn.GELU) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.lin1(x)))

class Adapter(nn.Module):
    def __init__(self, dim: int, bottleneck: int = 64, skip_connect: bool = True):
        super().__init__()
        self.skip_connect = skip_connect
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.up(self.act(self.down(x)))
        if self.skip_connect:
            return x + out
        return out

class AugAdapter(Adapter):
    pass
'''
    common_path.write_text(code)
    print(f"[SFRecSAM] Patched missing common.py at: {common_path}")


# =========================================================
# HIGH-FREQUENCY MAP, PROMPTS
# =========================================================
def make_high_frequency_map(images: torch.Tensor) -> torch.Tensor:
    """
    Differentiable high-frequency approximation for SFRecSAM SFF input.
    Paper uses Haar wavelet high-frequency image. This is a practical PyTorch
    equivalent using local average subtraction so training can run inside your
    current pipeline.

    Input : [B,1,H,W] or [B,3,H,W], values normalized by your transform.
    Output: same shape as input.
    """
    if images.dim() != 4:
        raise ValueError("images must be [B,C,H,W]")
    blur = F.avg_pool2d(images, kernel_size=5, stride=1, padding=2)
    hfc = torch.abs(images - blur)
    hfc_min = hfc.amin(dim=(2, 3), keepdim=True)
    hfc_max = hfc.amax(dim=(2, 3), keepdim=True)
    hfc = (hfc - hfc_min) / (hfc_max - hfc_min + EPS)
    return hfc


def random_positive_point_from_mask(masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Paper uses random single-point prompt. This creates one positive point from
    the GT mask for each image. Shape expected by SFRecSAM:
        coords: [B, 1, 2]
        labels: [B, 1]
    Coordinates are x,y in 256 input frame.
    """
    b, _, h, w = masks.shape
    coords = []
    labels = []

    for i in range(b):
        m = masks[i, 0]
        ys, xs = torch.where(m > 0.5)
        if len(xs) == 0:
            x = torch.tensor(w // 2, device=masks.device, dtype=torch.float32)
            y = torch.tensor(h // 2, device=masks.device, dtype=torch.float32)
            lab = torch.tensor(0, device=masks.device, dtype=torch.long)
        else:
            idx = torch.randint(0, len(xs), (1,), device=masks.device).item()
            x = xs[idx].float()
            y = ys[idx].float()
            lab = torch.tensor(1, device=masks.device, dtype=torch.long)
        coords.append(torch.stack([x, y]).view(1, 2))
        labels.append(lab.view(1))

    return torch.stack(coords, dim=0), torch.stack(labels, dim=0)


def center_positive_point_from_mask(masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    b, _, h, w = masks.shape
    coords = []
    labels = []
    for i in range(b):
        m = masks[i, 0]
        ys, xs = torch.where(m > 0.5)
        if len(xs) == 0:
            x = torch.tensor(w // 2, device=masks.device, dtype=torch.float32)
            y = torch.tensor(h // 2, device=masks.device, dtype=torch.float32)
            lab = torch.tensor(0, device=masks.device, dtype=torch.long)
        else:
            x = xs.float().mean()
            y = ys.float().mean()
            lab = torch.tensor(1, device=masks.device, dtype=torch.long)
        coords.append(torch.stack([x, y]).view(1, 2))
        labels.append(lab.view(1))
    return torch.stack(coords, dim=0), torch.stack(labels, dim=0)


# =========================================================
# MODEL BUILD
# =========================================================
def build_model(device, sfrecsam_repo="external/SFRecSAM", sam_checkpoint: Optional[str] = None):
    """
    Build SFRecSAM using authors' modules.

    You must first clone:
        git clone https://github.com/dodooo1/SFRecSAM.git external/SFRecSAM

    Optional: provide SAM ViT-B checkpoint if you have it.
    """
    sfrecsam_repo = os.path.abspath(sfrecsam_repo)
    _write_common_py_if_missing(sfrecsam_repo)

    if sfrecsam_repo not in sys.path:
        sys.path.insert(0, sfrecsam_repo)

    try:
        from model.segment_anything_sfrecsam.image_encoder import ImageEncoderViT
        from model.segment_anything_sfrecsam.prompt_encoder import PromptEncoder
        from model.segment_anything_sfrecsam.mask_decoder import MaskDecoder
        from model.segment_anything_sfrecsam.sfrecsam import SFRecSam
        try:
            from segment_anything.modeling.transformer import TwoWayTransformer
        except Exception:
            from model.segment_anything_sfrecsam.transformer import TwoWayTransformer
    except Exception as e:
        raise RuntimeError(
            "Could not import official SFRecSAM modules.\n"
            "Clone the repo first:\n"
            "  git clone https://github.com/dodooo1/SFRecSAM.git external/SFRecSAM\n"
            "Also install Meta SAM if needed:\n"
            "  pip install git+https://github.com/facebookresearch/segment-anything.git\n"
            f"Original import error: {repr(e)}"
        )

    prompt_embed_dim = 256
    image_size = 256
    vit_patch_size = 8
    image_embedding_size = image_size // vit_patch_size

    image_encoder = ImageEncoderViT(
        img_size=image_size,
        patch_size=vit_patch_size,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        out_chans=prompt_embed_dim,
        qkv_bias=True,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        use_abs_pos=True,
        use_rel_pos=True,
        rel_pos_zero_init=True,
        window_size=14,
        global_attn_indexes=(2, 5, 8, 11),
    )

    prompt_encoder = PromptEncoder(
        embed_dim=prompt_embed_dim,
        image_embedding_size=(image_embedding_size, image_embedding_size),
        input_image_size=(image_size, image_size),
        mask_in_chans=16,
    )

    mask_decoder = MaskDecoder(
        num_multimask_outputs=3,
        transformer=TwoWayTransformer(
            depth=2,
            embedding_dim=prompt_embed_dim,
            mlp_dim=2048,
            num_heads=8,
        ),
        transformer_dim=prompt_embed_dim,
        iou_head_depth=3,
        iou_head_hidden_dim=256,
    )

    model = SFRecSam(
        image_encoder=image_encoder,
        prompt_encoder=prompt_encoder,
        mask_decoder=mask_decoder,
        pixel_mean=[123.675, 116.28, 103.53],
        pixel_std=[58.395, 57.12, 57.375],
    )

    # Load checkpoint if supplied. Use strict=False because official checkpoints may
    # include SAM keys or module prefixes.
    if sam_checkpoint is not None and os.path.exists(sam_checkpoint):
        ckpt = torch.load(sam_checkpoint, map_location="cpu")
        if isinstance(ckpt, dict) and "model" in ckpt:
            ckpt = ckpt["model"]
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        print(f"[SFRecSAM] Loaded checkpoint: {sam_checkpoint}")
        print(f"[SFRecSAM] Missing keys: {len(missing)} | Unexpected keys: {len(unexpected)}")
    else:
        print("[SFRecSAM] WARNING: No checkpoint loaded. Training starts from random/SAM-uninitialized weights.")
        print("[SFRecSAM] For paper-faithful comparison, use authors' checkpoint or SAM ViT-B initialization.")

    model.to(device)
    return model


# =========================================================
# TRAIN / PREDICT / LOAD
# =========================================================
def train_segmentation(
    model,
    train_loader,
    val_loader,
    device,
    epochs=150,
    lr=5e-4,
    save_path="saved_models/sfrecsam_seed_42.pth",
    early_stopping_patience=15,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    loss_fn = SFRecSAMLoss(pos_weight=5.0)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    no_improve = 0
    train_history, val_history = [], []

    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches  : {len(val_loader)}")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        model.train()
        train_loss_sum = 0.0

        for images, masks in tqdm(train_loader, desc=f"Train {epoch + 1}/{epochs}"):
            images = images.to(device, dtype=torch.float32)
            masks = masks.to(device, dtype=torch.float32)

            if images.shape[-2:] != (256, 256):
                images = F.interpolate(images, size=(256, 256), mode="bilinear", align_corners=False)
                masks = F.interpolate(masks, size=(256, 256), mode="nearest")

            hfc = make_high_frequency_map(images)
            pt = random_positive_point_from_mask(masks)

            optimizer.zero_grad()
            out = model(images, hfc, pt)
            logits = out["masks"]
            loss, loss_dict = loss_fn(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += loss.item()

        avg_train = train_loss_sum / max(len(train_loader), 1)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Val   {epoch + 1}/{epochs}"):
                images = images.to(device, dtype=torch.float32)
                masks = masks.to(device, dtype=torch.float32)

                if images.shape[-2:] != (256, 256):
                    images = F.interpolate(images, size=(256, 256), mode="bilinear", align_corners=False)
                    masks = F.interpolate(masks, size=(256, 256), mode="nearest")

                hfc = make_high_frequency_map(images)
                pt = center_positive_point_from_mask(masks)
                out = model(images, hfc, pt)
                logits = out["masks"]
                loss, _ = loss_fn(logits, masks)
                val_loss_sum += loss.item()

        avg_val = val_loss_sum / max(len(val_loader), 1)
        scheduler.step(avg_val)
        train_history.append(avg_train)
        val_history.append(avg_val)

        print(f"Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        if avg_val < best_val_loss - 1e-5:
            best_val_loss = avg_val
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), save_path)
            no_improve = 0
            print(f"Saved best model to: {save_path}")
        else:
            no_improve += 1
            print(f"No improvement: {no_improve}/{early_stopping_patience}")

        if no_improve >= early_stopping_patience:
            print("Early stopping triggered")
            break

    model.load_state_dict(best_model_wts)
    return model, train_history, val_history


def deterministic_predict(model, images):
    model.eval()
    device = next(model.parameters()).device
    images = images.to(device, dtype=torch.float32)

    original_size = images.shape[-2:]
    if original_size != (256, 256):
        images_256 = F.interpolate(images, size=(256, 256), mode="bilinear", align_corners=False)
    else:
        images_256 = images

    # During test, no GT prompt is available in evaluate_dataset. Use center point.
    # This is a fixed prompt protocol. Report it as "center-point prompted SFRecSAM".
    b = images_256.shape[0]
    coords = torch.tensor([[[128.0, 128.0]]], device=device).repeat(b, 1, 1)
    labels = torch.ones((b, 1), device=device, dtype=torch.long)
    pt = (coords, labels)

    with torch.no_grad():
        hfc = make_high_frequency_map(images_256)
        out = model(images_256, hfc, pt)
        logits = out["masks"]
        prob = torch.sigmoid(logits)
        if prob.shape[-2:] != original_size:
            prob = F.interpolate(prob, size=original_size, mode="bilinear", align_corners=False)

        entropy = -(
            prob * torch.log(prob + EPS) +
            (1.0 - prob) * torch.log(1.0 - prob + EPS)
        )
        var_map = torch.zeros_like(prob)
        mutual_info = torch.zeros_like(prob)

    return prob, var_map, entropy, mutual_info


def load_model_weights(model, path, device):
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model
