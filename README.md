# BUSI five-seed, six-checkpoint experiment

Six configurations (3 architectures × 2 checkpoint selectors):

| Name | Training objective | Checkpoint selection |
|---|---|---|
| cnn_custom_val | Original entropy-guided boundary loss | Minimum validation loss |
| cnn_custom_dice | Original entropy-guided boundary loss | Maximum validation Dice |
| cnn_plain_val | Segmentation loss only | Minimum validation loss |
| cnn_plain_dice | Segmentation loss only | Maximum validation Dice |
| cnn_uniform_val | Segmentation + uniform boundary loss | Minimum validation loss |
| cnn_uniform_dice | Segmentation + uniform boundary loss | Maximum validation Dice |

The script trains each architecture **once per seed**, saving BOTH selection checkpoints every run (15 trainings, 30 checkpoint evaluations). Both checkpoint selectors use the same training trajectory and early stopping based on **validation loss**, to keep comparisons paired. This means Dice-best selection is limited to epochs reached before loss-based early stopping. Training loss is not changed by the selection strategy.

Place BUSI dataset in `assets/{benign,malignant,normal}/`, as in original code. Install `pip install -r requirements.txt`.

Run all:

```bash
python main.py --models cnn_custom_val cnn_custom_dice cnn_plain_val cnn_plain_dice cnn_uniform_val cnn_uniform_dice --seeds 42 52 62 72 82 --split-file fixed_split_indices.npz --eval
```

Run validation-loss selections only (both checkpoint types still saved during training):

```bash
python main.py --models cnn_custom_val cnn_plain_val cnn_uniform_val --seeds 42 52 62 72 82 --split-file fixed_split_indices.npz --eval
```

Run Dice selection after training (reuses existing checkpoints):

```bash
python main.py --models cnn_custom_dice cnn_plain_dice cnn_uniform_dice --seeds 42 52 62 72 82 --split-file fixed_split_indices.npz --skip-existing --eval
```

Smoke test: `python main.py --models cnn_custom_val --seeds 42 --epochs 2 --eval`.

Results: `results_five_seeds/cnn_<architecture>/seed_<seed>/best_val.pth`, `best_dice.pth`, `history.csv`; metrics per configuration under `cnn_<architecture>_<selection>/seed_<seed>/`, and cumulative `summary.csv`.

**Reproducibility caveats:** The exact original `fixed_split_indices.npz` is not bundled. The image enumeration order must match the order used to create that file. Confirm test class counts and case identity. The original model and evaluation utilities are retained. This package has been syntax-checked but not trained on BUSI here. Review original augmentation and loss implementations before reporting paper results. Component-level false-positive metrics are not automatically provided by this evaluator.
