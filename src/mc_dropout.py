import numpy as np
import torch


EPS = 1e-8


def enable_dropout(model):
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)):
            module.train()


@torch.no_grad()
def mc_dropout_stats(model, x, passes=30):
    model.eval()
    enable_dropout(model)

    preds = []
    for _ in range(passes):
        logits = model(x)
        probs = torch.sigmoid(logits)
        preds.append(probs.detach().cpu().numpy())

    preds = np.stack(preds, axis=0)
    prob_mean = np.mean(preds, axis=0)[0, 0].astype(np.float32)
    variance = np.var(preds, axis=0)[0, 0].astype(np.float32)

    expected_entropy = -np.mean(
        preds * np.log(preds + EPS) + (1.0 - preds) * np.log(1.0 - preds + EPS),
        axis=0,
    )[0, 0].astype(np.float32)

    predictive_entropy = -(
        prob_mean * np.log(prob_mean + EPS) + (1.0 - prob_mean) * np.log(1.0 - prob_mean + EPS)
    ).astype(np.float32)

    mutual_info = (predictive_entropy - expected_entropy).astype(np.float32)
    mutual_info = np.clip(mutual_info, 0.0, None)

    return {
        "prob_mean": prob_mean,
        "variance": variance,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_info": mutual_info,
        "all_passes": preds[:, 0, 0].astype(np.float32),
    }


@torch.no_grad()
def ensemble_stats(models, x):
    preds = []
    for model in models:
        model.eval()
        logits = model(x)
        probs = torch.sigmoid(logits)
        preds.append(probs.detach().cpu().numpy())

    preds = np.stack(preds, axis=0)
    prob_mean = np.mean(preds, axis=0)[0, 0].astype(np.float32)
    variance = np.var(preds, axis=0)[0, 0].astype(np.float32)

    expected_entropy = -np.mean(
        preds * np.log(preds + EPS) + (1.0 - preds) * np.log(1.0 - preds + EPS),
        axis=0,
    )[0, 0].astype(np.float32)

    predictive_entropy = -(
        prob_mean * np.log(prob_mean + EPS) + (1.0 - prob_mean) * np.log(1.0 - prob_mean + EPS)
    ).astype(np.float32)

    mutual_info = (predictive_entropy - expected_entropy).astype(np.float32)
    mutual_info = np.clip(mutual_info, 0.0, None)

    return {
        "prob_mean": prob_mean,
        "variance": variance,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_info": mutual_info,
        "all_passes": preds[:, 0, 0].astype(np.float32),
    }
