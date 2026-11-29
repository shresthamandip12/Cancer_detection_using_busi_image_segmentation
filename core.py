import csv
import copy
import random

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import (
    Subset,
    WeightedRandomSampler,
)

from original_custom_reference import (
    PlainCNNUNet,
    SegmentationLoss,
    BoundaryLoss,
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(
        True,
        warn_only=True,
    )


# ============================================================
# MODEL
# ============================================================

def make_model(device):

    return PlainCNNUNet(
        encoder_name="resnet34",
        in_channels=1,
        classes=1,
    ).to(device)


# ============================================================
# WEIGHTED SAMPLER
# ============================================================

def sampler_for(dataset, seed=42):
    """Exact sampling-weight computation used in the original experiment.

    Accessing dataset[i] intentionally applies training augmentations and
    consumes RNG before model initialization. The seed parameter is kept
    for compatibility, but the global PyTorch generator is used.
    """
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


# ============================================================
# LOSS FUNCTIONS
# ============================================================

def loss_for(logits, masks, mode):
    """
    Three controlled objectives.

    plain:
        Original segmentation loss.

    uniform:
        Segmentation + boundary supervision,
        entropy weighting disabled.

    custom:
        Original proposed entropy-guided
        boundary supervision.
    """

    segmentation_loss, _ = SegmentationLoss(pos_weight=5.0, focal_alpha=0.8, focal_gamma=2.0)(
        logits,
        masks,
    )

    if mode == "plain":
        return segmentation_loss

    probabilities = torch.sigmoid(logits)

    if mode == "uniform":

        boundary_loss = BoundaryLoss(
            uncertainty_boost=0.0
        )(
            probabilities,
            masks,
        )

    elif mode == "custom":

        boundary_loss = BoundaryLoss(
            uncertainty_boost=2.0
        )(
            probabilities,
            masks,
        )

    else:

        raise ValueError(
            f"Unknown mode: {mode}"
        )

    return (
        segmentation_loss
        + 0.10 * boundary_loss
    )


# ============================================================
# VALIDATION DICE
# ============================================================

def dice_batch(logits, masks):

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities >= 0.5
    ).float()

    dims = (1, 2, 3)

    intersection = (
        predictions * masks
    ).sum(dim=dims)

    denominator = (
        predictions.sum(dim=dims)
        + masks.sum(dim=dims)
    )

    return torch.where(
        denominator == 0,
        torch.ones_like(denominator),
        (
            2 * intersection + 1e-6
        ) / (
            denominator + 1e-6
        ),
    )


# ============================================================
# TRAINING
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    device,
    mode,
    checkpoint_path,
    selection="val",
    epochs=150,
    patience=12,
    lr=1e-4,
):

    if selection not in ("val", "dice"):
        raise ValueError(
            "selection must be 'val' or 'dice'"
        )

    checkpoint_path = Path(checkpoint_path)

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=(
                "min"
                if selection == "val"
                else "max"
            ),
            factor=0.5,
            patience=6,
        )
    )

    best_metric = (
        float("inf")
        if selection == "val"
        else -float("inf")
    )

    best_epoch = 0
    no_improvement = 0

    history = []

    best_weights = None

    for epoch in range(1, epochs + 1):

        # ====================================================
        # TRAIN
        # ====================================================

        model.train()

        train_loss_sum = 0.0
        train_batches = 0

        for images, masks in train_loader:

            images = images.to(
                device,
                dtype=torch.float32,
            )

            masks = masks.to(
                device,
                dtype=torch.float32,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(images)

            loss = loss_for(
                logits,
                masks,
                mode,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite training loss"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        train_loss = (
            train_loss_sum / train_batches
        )

        # ====================================================
        # VALIDATION
        # ====================================================

        model.eval()

        val_loss_sum = 0.0
        val_batches = 0

        val_dice_sum = 0.0
        val_images = 0

        with torch.no_grad():

            for images, masks in val_loader:

                images = images.to(
                    device,
                    dtype=torch.float32,
                )

                masks = masks.to(
                    device,
                    dtype=torch.float32,
                )

                logits = model(images)

                loss = loss_for(
                    logits,
                    masks,
                    mode,
                )

                val_loss_sum += loss.item()
                val_batches += 1

                dices = dice_batch(
                    logits,
                    masks,
                )

                val_dice_sum += (
                    dices.sum().item()
                )

                val_images += images.size(0)

        # Preserve original batch-mean validation loss.
        val_loss = (
            val_loss_sum / val_batches
        )

        val_dice = (
            val_dice_sum / val_images
        )

        if selection == "val":

            metric = val_loss

            improved = (
                metric < best_metric - 1e-5
            )

        else:

            metric = val_dice

            improved = (
                metric > best_metric + 1e-5
            )

        scheduler.step(metric)

        if improved:

            best_metric = metric
            best_epoch = epoch

            no_improvement = 0

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                best_weights,
                checkpoint_path,
            )

        else:

            no_improvement += 1

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "learning_rate": current_lr,
            "improved": int(improved),
        })

        print(
            f"model={mode} "
            f"selection={selection} "
            f"epoch={epoch} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_dice={val_dice:.4f} "
            f"best_epoch={best_epoch} "
            f"patience={no_improvement}/{patience}",
            flush=True,
        )

        if no_improvement >= patience:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    # ========================================================
    # LOAD BEST CHECKPOINT
    # ========================================================

    if best_weights is None:
        raise RuntimeError(
            "No valid checkpoint was saved."
        )

    model.load_state_dict(best_weights)

    # ========================================================
    # SAVE TRAINING HISTORY
    # ========================================================

    history_path = (
        checkpoint_path.parent / "history.csv"
    )

    with open(
        history_path,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "val_dice",
                "learning_rate",
                "improved",
            ],
        )

        writer.writeheader()
        writer.writerows(history)

    return {
        "best_epoch": best_epoch,
        "best_metric": float(best_metric),
        "selection": selection,
        "epochs_completed": len(history),
        "checkpoint": str(checkpoint_path),
    }


# ============================================================
# PREDICTION
# ============================================================

def predict(model, images, mc_passes=1):
    """
    Deterministic prediction with the same
    four-output interface as your evaluator.
    """

    if mc_passes != 1:
        raise ValueError(
            "Only deterministic inference is supported."
        )

    model.eval()

    with torch.no_grad():

        logits = model(images)

        probabilities = torch.sigmoid(logits)

        entropy = -(
            probabilities
            * torch.log(probabilities + 1e-8)
            +
            (1 - probabilities)
            * torch.log(1 - probabilities + 1e-8)
        )

        variance = torch.zeros_like(
            probabilities
        )

        mutual_information = torch.zeros_like(
            probabilities
        )

    return (
        probabilities,
        variance,
        entropy,
        mutual_information,
    )