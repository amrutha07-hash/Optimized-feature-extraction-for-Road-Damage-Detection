"""
train_vit.py

Trains the ViT branch: fine-tunes vit_base_patch16_224 end-to-end
(own classification head) on the road-damage classification dataset.

Usage:
    python train_vit.py
"""

import os
import json
import time

from config import config
from utils.seed import set_seed
from utils.plotting import (
    plot_loss_curve, plot_accuracy_curve, plot_lr_curve,
    plot_precision_recall_f1_curves, plot_class_distribution,
)
from training.dataloader import get_dataloaders
from training.train_engine import train_model
from models.vit_model import build_model


def main():
    paths = config.get_model_paths("vit")

    print("=" * 70)
    print("RoadDamage: Branch 1/4 -- Vision Transformer (ViT)")
    print(f"Model     : {config.MODEL_NAME}")
    print(f"Device    : {config.DEVICE}")
    print(f"Epochs    : {config.EPOCHS} | Batch size: {config.BATCH_SIZE} | LR: {config.LEARNING_RATE}")
    print("=" * 70)

    set_seed(config.SEED)

    train_loader, val_loader, test_loader, class_names = get_dataloaders()
    print(f"[INFO] Classes: {class_names}")
    print(f"[INFO] Train samples: {len(train_loader.dataset)} | "
          f"Val samples: {len(val_loader.dataset)} | Test samples: {len(test_loader.dataset)}")

    counts = {}
    for cls in class_names:
        counts[cls] = len(os.listdir(os.path.join(config.TRAIN_DIR, cls)))
    plot_class_distribution(counts, paths["graphs_dir"], split_name="train")

    model = build_model()

    start_time = time.time()
    model, history, epoch_val_metrics = train_model(
        model, train_loader, val_loader, paths,
        epochs=config.EPOCHS, lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY,
        optimizer_name=config.OPTIMIZER, scheduler_name=config.SCHEDULER,
        patience=config.EARLY_STOPPING_PATIENCE, device=config.DEVICE,
        label_smoothing=config.LABEL_SMOOTHING,
    )
    training_time = time.time() - start_time

    plot_loss_curve(history, paths["graphs_dir"])
    plot_accuracy_curve(history, paths["graphs_dir"])
    plot_lr_curve(history, paths["graphs_dir"])
    plot_precision_recall_f1_curves(epoch_val_metrics, paths["graphs_dir"])

    with open(paths["history_json"], "w") as f:
        json.dump(history, f, indent=2)
    with open(paths["training_time_json"], "w") as f:
        json.dump({"training_time_sec": training_time}, f, indent=2)

    print(f"\n[DONE] ViT training complete in {training_time/60:.1f} min.")
    print(f"Best model : {paths['best_model_path']}")
    print(f"Graphs saved to: {paths['graphs_dir']}")
    print("\nNext step: python evaluate.py --model vit")


if __name__ == "__main__":
    main()
