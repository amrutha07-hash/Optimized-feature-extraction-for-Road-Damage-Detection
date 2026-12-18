"""
train_features.py

Shared training logic for the HOG, LBP, and Fusion branches: extracts
(or loads cached) features, standardizes them, trains an MLP
classifier, and saves checkpoints/graphs/history into that branch's
own results/graphs/weights subfolders.

Normally invoked via the thin wrappers train_hog.py / train_lbp.py /
train_fusion.py, but can also be called directly:

    python train_features.py --model hog
    python train_features.py --model lbp
    python train_features.py --model fusion
"""

import argparse
import json
import os
import pickle
import time

import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from config import config
from utils.seed import set_seed
from utils.plotting import (
    plot_loss_curve, plot_accuracy_curve, plot_precision_recall_f1_curves,
    plot_class_distribution,
)
from training.feature_dataset import load_feature_splits
from training.feature_train_engine import train_mlp
from models.mlp_classifier import MLPClassifier


def main(model_type: str):
    assert model_type in ("hog", "lbp", "fusion"), \
        "train_features.py only supports 'hog', 'lbp', or 'fusion'"

    paths = config.get_model_paths(model_type)
    set_seed(config.SEED)

    print("=" * 70)
    print(f"RoadDamage: Branch -- {config.MODEL_DISPLAY_NAMES[model_type]}")
    print(f"Device: {config.DEVICE}")
    print("=" * 70)

    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_feature_splits(model_type)
    print(f"[INFO] Feature vector length: {X_train.shape[1]}")
    print(f"[INFO] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    counts = {c: int((y_train == i).sum()) for i, c in enumerate(class_names)}
    plot_class_distribution(counts, paths["graphs_dir"], split_name="train")

    # standardize features (critical for HOG/LBP/ViT vectors, especially
    # when concatenated together in the Fusion branch, since they live on
    # very different numeric scales)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    with open(paths["scaler_path"], "wb") as f:
        pickle.dump(scaler, f)

    train_ds = TensorDataset(torch.tensor(X_train_s, dtype=torch.float32),
                              torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val_s, dtype=torch.float32),
                            torch.tensor(y_val, dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=config.MLP_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.MLP_BATCH_SIZE, shuffle=False)

    model = MLPClassifier(
        input_dim=X_train.shape[1],
        num_classes=config.NUM_CLASSES,
        hidden_dims=config.MLP_HIDDEN_DIMS,
        dropout=config.MLP_DROPOUT,
    ).to(config.DEVICE)

    start_time = time.time()
    model, history, epoch_val_metrics = train_mlp(
        model, train_loader, val_loader, paths,
        epochs=config.MLP_EPOCHS, lr=config.MLP_LEARNING_RATE,
        weight_decay=config.MLP_WEIGHT_DECAY, device=config.DEVICE,
        patience=config.MLP_EARLY_STOPPING_PATIENCE,
    )
    training_time = time.time() - start_time

    plot_loss_curve(history, paths["graphs_dir"])
    plot_accuracy_curve(history, paths["graphs_dir"])
    plot_precision_recall_f1_curves(epoch_val_metrics, paths["graphs_dir"])

    with open(paths["history_json"], "w") as f:
        json.dump(history, f, indent=2)
    with open(paths["training_time_json"], "w") as f:
        json.dump({"training_time_sec": training_time}, f, indent=2)

    print(f"\n[DONE] {config.MODEL_DISPLAY_NAMES[model_type]} training complete "
          f"in {training_time/60:.1f} min.")
    print(f"Best model: {paths['best_model_path']}")
    print(f"Graphs saved to: {paths['graphs_dir']}")
    print(f"\nNext step: python evaluate.py --model {model_type}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the HOG, LBP, or Fusion branch")
    parser.add_argument("--model", choices=["hog", "lbp", "fusion"], required=True)
    args = parser.parse_args()
    main(args.model)
