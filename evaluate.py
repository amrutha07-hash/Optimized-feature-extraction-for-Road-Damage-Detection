"""
evaluate.py

Evaluates a trained branch (vit / hog / lbp / fusion) on the held-out
test set: computes every metric, saves metrics.csv, results.csv, the
classification report, confusion matrix, ROC curve, PR curve, and
benchmarks end-to-end inference time (raw image -> prediction) on a
sample of test images.

Usage:
    python evaluate.py --model vit
    python evaluate.py --model hog
    python evaluate.py --model lbp
    python evaluate.py --model fusion
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import config
from utils.seed import set_seed
from utils.metrics import compute_all_metrics
from utils.plotting import plot_confusion_matrix, plot_roc_curve, plot_pr_curve, plot_class_distribution
from predict import load_model, predict_image


def run_inference_vit(model, loader, device):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = probs.argmax(dim=1)
            all_labels.extend(labels.numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def run_inference_features(model, scaler, X_test, y_test, device):
    model.eval()
    X_scaled = scaler.transform(X_test)
    tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    return np.array(y_test), preds, probs


def benchmark_inference_time(model_type, test_pairs, n_samples):
    """Times full raw-image-to-prediction inference (including feature
    extraction for hog/lbp/fusion) on a random sample of test images,
    for a fair training-independent 'inference speed' comparison."""
    import random
    rnd = random.Random(config.SEED)
    sample = rnd.sample(test_pairs, min(n_samples, len(test_pairs)))

    loaded = load_model(model_type)
    times = []
    for img_path, _ in sample:
        result = predict_image(img_path, loaded=loaded, model_type=model_type)
        times.append(result["inference_time_sec"])
    return float(np.mean(times) * 1000) if times else float("nan")  # ms


def main(model_type: str):
    set_seed(config.SEED)
    paths = config.get_model_paths(model_type)

    if not os.path.isfile(paths["best_model_path"]):
        raise FileNotFoundError(
            f"Best model checkpoint not found at {paths['best_model_path']}. "
            f"Run the training script for '{model_type}' first."
        )

    class_names = config.CLASS_NAMES
    print(f"[INFO] Evaluating branch: {config.MODEL_DISPLAY_NAMES[model_type]}")

    if model_type == "vit":
        from training.dataloader import get_dataloaders
        _, _, test_loader, class_names = get_dataloaders()

        counts = {}
        for cls in class_names:
            counts[cls] = len(os.listdir(os.path.join(config.TEST_DIR, cls)))
        plot_class_distribution(counts, paths["graphs_dir"], split_name="test")

        from models.vit_model import build_model
        model = build_model()
        model.load_state_dict(torch.load(paths["best_model_path"], map_location=config.DEVICE))
        print(f"[INFO] Loaded best model from {paths['best_model_path']}")

        y_true, y_pred, y_probs = run_inference_vit(model, test_loader, config.DEVICE)

        from training.feature_dataset import list_image_label_pairs
        test_pairs = list_image_label_pairs(config.TEST_DIR, class_names)

    else:  # hog / lbp / fusion
        import pickle
        from training.feature_dataset import load_feature_splits, list_image_label_pairs
        from models.mlp_classifier import MLPClassifier

        _, _, _, _, X_test, y_test, class_names = load_feature_splits(model_type)

        counts = {c: int((y_test == i).sum()) for i, c in enumerate(class_names)}
        plot_class_distribution(counts, paths["graphs_dir"], split_name="test")

        with open(paths["scaler_path"], "rb") as f:
            scaler = pickle.load(f)

        model = MLPClassifier(
            input_dim=X_test.shape[1], num_classes=config.NUM_CLASSES,
            hidden_dims=config.MLP_HIDDEN_DIMS, dropout=config.MLP_DROPOUT,
        ).to(config.DEVICE)
        model.load_state_dict(torch.load(paths["best_model_path"], map_location=config.DEVICE))
        print(f"[INFO] Loaded best model from {paths['best_model_path']}")

        y_true, y_pred, y_probs = run_inference_features(model, scaler, X_test, y_test, config.DEVICE)

        test_pairs = list_image_label_pairs(config.TEST_DIR, class_names)

    result = compute_all_metrics(y_true, y_pred, y_probs, class_names)
    metrics = result["metrics"]
    cm = result["confusion_matrix"]
    report = result["classification_report"]

    print(f"\n[INFO] Benchmarking end-to-end inference time on "
          f"{config.INFERENCE_BENCHMARK_SAMPLES} sample images ...")
    avg_inference_ms = benchmark_inference_time(
        model_type, test_pairs, config.INFERENCE_BENCHMARK_SAMPLES
    )
    metrics["avg_inference_time_ms"] = avg_inference_ms

    print("\n" + "=" * 60)
    print(f"TEST SET EVALUATION RESULTS -- {config.MODEL_DISPLAY_NAMES[model_type]}")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"{k:24s}: {v:.4f}")
    print("\nClassification Report:\n")
    print(report)

    with open(paths["metrics_csv"], "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            writer.writerow([k, v])

    with open(paths["results_csv"], "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_label", "predicted_label"] + [f"prob_{c}" for c in class_names])
        for i in range(len(y_true)):
            writer.writerow([class_names[y_true[i]], class_names[y_pred[i]]] + list(y_probs[i]))

    with open(os.path.join(paths["results_dir"], "classification_report.txt"), "w") as f:
        f.write(report)

    plot_confusion_matrix(cm, class_names, paths["graphs_dir"])
    plot_roc_curve(y_true, y_probs, class_names, paths["graphs_dir"])
    plot_pr_curve(y_true, y_probs, class_names, paths["graphs_dir"])

    print(f"\n[DONE] metrics.csv      -> {paths['metrics_csv']}")
    print(f"[DONE] results.csv      -> {paths['results_csv']}")
    print(f"[DONE] confusion matrix -> {os.path.join(paths['graphs_dir'], 'confusion_matrix.png')}")
    print(f"[DONE] ROC / PR curves  -> {paths['graphs_dir']}")
    print(f"\nOnce all 4 branches are evaluated, run: python compare_models.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained branch on the test set")
    parser.add_argument("--model", choices=config.MODEL_TYPES, required=True)
    args = parser.parse_args()
    main(args.model)
