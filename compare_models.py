"""
compare_models.py

Reads the metrics.csv (from evaluate.py) and training_time.json (from
the training scripts) for every branch that has been trained AND
evaluated, and builds:

    results/comparison.csv               -- one row per model
    graphs/comparison_bar_chart.png      -- accuracy/precision/recall/F1 bars
    graphs/comparison_time_chart.png     -- training time / inference time bars

Run this LAST, after training + evaluating whichever of
vit / hog / lbp / fusion you want to compare.

Usage:
    python compare_models.py
"""

import csv
import json
import os

from config import config
from utils.plotting import plot_comparison_bar_chart, plot_time_comparison_chart


def load_metrics_csv(path):
    if not os.path.isfile(path):
        return None
    metrics = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if len(row) != 2:
                continue
            key, value = row
            try:
                metrics[key] = float(value)
            except ValueError:
                metrics[key] = value
    return metrics


def load_training_time(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f).get("training_time_sec")


def main():
    rows = []
    skipped = []

    for model_type in config.MODEL_TYPES:
        paths = config.get_model_paths(model_type)
        metrics = load_metrics_csv(paths["metrics_csv"])
        if metrics is None:
            skipped.append(model_type)
            continue

        training_time = load_training_time(paths["training_time_json"])

        rows.append({
            "model": config.MODEL_DISPLAY_NAMES[model_type],
            "model_type": model_type,
            "accuracy": metrics.get("accuracy"),
            "precision_macro": metrics.get("precision_macro"),
            "recall_macro": metrics.get("recall_macro"),
            "f1_macro": metrics.get("f1_macro"),
            "roc_auc_ovr": metrics.get("roc_auc_ovr"),
            "balanced_accuracy": metrics.get("balanced_accuracy"),
            "matthews_corrcoef": metrics.get("matthews_corrcoef"),
            "training_time_sec": training_time,
            "avg_inference_time_ms": metrics.get("avg_inference_time_ms"),
        })

    if skipped:
        print(f"[WARN] Skipping branches with no evaluate.py results yet: {skipped}")
        print("       Run 'python evaluate.py --model <name>' for each first.")

    if not rows:
        print("[ERROR] No evaluated branches found. Nothing to compare.")
        return

    fieldnames = ["model", "model_type", "accuracy", "precision_macro", "recall_macro",
                  "f1_macro", "roc_auc_ovr", "balanced_accuracy", "matthews_corrcoef",
                  "training_time_sec", "avg_inference_time_ms"]

    with open(config.COMPARISON_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    plot_comparison_bar_chart(rows, config.COMPARISON_CHART)
    time_chart_path = os.path.join(config.GRAPHS_DIR, "comparison_time_chart.png")
    plot_time_comparison_chart(rows, time_chart_path)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    header = f"{'Model':<24}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}"
    print(header)
    print("-" * len(header))
    for row in rows:
        acc = row["accuracy"] or 0
        prec = row["precision_macro"] or 0
        rec = row["recall_macro"] or 0
        f1 = row["f1_macro"] or 0
        print(f"{row['model']:<24}{acc*100:>9.2f}%{prec*100:>10.2f}%{rec*100:>8.2f}%{f1*100:>8.2f}%")

    best = max(rows, key=lambda r: r["accuracy"] or 0)
    print(f"\nBest by accuracy: {best['model']} ({(best['accuracy'] or 0)*100:.2f}%)")

    print(f"\n[DONE] comparison.csv -> {config.COMPARISON_CSV}")
    print(f"[DONE] comparison chart -> {config.COMPARISON_CHART}")
    print(f"[DONE] time chart -> {time_chart_path}")


if __name__ == "__main__":
    main()
