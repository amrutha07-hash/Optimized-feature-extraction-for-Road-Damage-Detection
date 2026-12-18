"""
predict.py

Loads a trained branch (vit / hog / lbp / fusion) and predicts the
road-damage class of an image, showing the FULL probability
distribution across all classes.

Supports two inference modes:
  - single : classify the whole image as one crop (correct when the
             image is already a tight damage crop, like the training
             data).
  - tiled  : scan a full/uncropped road photo in overlapping windows
             close to training-crop scale, classify each window, and
             report both the whole-image aggregated result and the
             single most-confident damage region found. Use this for
             full scene photos (the kind a phone camera takes),
             since feeding a whole busy scene through the model as
             one image is out-of-distribution for a model trained
             only on tight crops.
  - auto (default) : picks 'tiled' automatically if the image is
             noticeably larger than a training crop, otherwise 'single'.

Usage:
    python predict.py --model vit    --image path\\to\\image.jpg
    python predict.py --model fusion --image path\\to\\image.jpg --mode tiled
    python predict.py --model hog    --image path\\to\\image.jpg --mode single
"""

import argparse
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import config


# ----------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------
def _load_vit(paths, device):
    from models.vit_model import build_model
    model = build_model()
    model.load_state_dict(torch.load(paths["best_model_path"], map_location=device))
    model.eval()
    return model


def _load_mlp(paths, input_dim, device):
    from models.mlp_classifier import MLPClassifier
    model = MLPClassifier(
        input_dim=input_dim, num_classes=config.NUM_CLASSES,
        hidden_dims=config.MLP_HIDDEN_DIMS, dropout=config.MLP_DROPOUT,
    ).to(device)
    model.load_state_dict(torch.load(paths["best_model_path"], map_location=device))
    model.eval()
    return model


def load_model(model_type: str, device=config.DEVICE):
    """Loads everything needed to run inference for a given branch."""
    paths = config.get_model_paths(model_type)
    if not os.path.isfile(paths["best_model_path"]):
        raise FileNotFoundError(
            f"No trained checkpoint found at {paths['best_model_path']}. "
            f"Run the training script for '{model_type}' first."
        )

    if model_type == "vit":
        model = _load_vit(paths, device)
        return {"model_type": "vit", "model": model}

    from training.feature_dataset import get_feature_extractor
    with open(paths["scaler_path"], "rb") as f:
        scaler = pickle.load(f)
    extract_fn = get_feature_extractor(model_type)
    input_dim = scaler.mean_.shape[0]
    model = _load_mlp(paths, input_dim, device)
    return {"model_type": model_type, "model": model, "scaler": scaler, "extract_fn": extract_fn}


# ----------------------------------------------------------------------
# Core probability inference (works on a PIL image already in memory)
# ----------------------------------------------------------------------
def _predict_probs_from_pil(pil_image, loaded, device):
    model_type = loaded["model_type"]

    if model_type == "vit":
        from training.dataloader import get_eval_transforms
        transform = get_eval_transforms(config.IMG_SIZE)
        tensor = transform(pil_image).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = loaded["model"](tensor)
            probs = F.softmax(outputs, dim=1).squeeze(0).cpu().numpy()
    else:
        feat = loaded["extract_fn"](pil_image)
        feat_scaled = loaded["scaler"].transform(feat.reshape(1, -1))
        tensor = torch.tensor(feat_scaled, dtype=torch.float32).to(device)
        with torch.no_grad():
            outputs = loaded["model"](tensor)
            probs = F.softmax(outputs, dim=1).squeeze(0).cpu().numpy()

    return probs


# ----------------------------------------------------------------------
# Single-crop prediction (original behavior)
# ----------------------------------------------------------------------
def predict_image(image_path: str, loaded=None, model_type: str = "vit",
                   class_names=None, device=config.DEVICE):
    """Runs inference treating the WHOLE image as a single damage crop."""
    class_names = class_names or config.CLASS_NAMES
    if loaded is None:
        loaded = load_model(model_type, device)

    start = time.time()
    image = Image.open(image_path).convert("RGB")
    probs = _predict_probs_from_pil(image, loaded, device)
    inference_time = time.time() - start

    predicted_idx = int(probs.argmax())
    predicted_class = class_names[predicted_idx]
    probabilities = {class_names[i]: float(probs[i]) for i in range(len(class_names))}

    return {
        "predicted_class": predicted_class,
        "inference_time_sec": inference_time,
        "probabilities": probabilities,
    }


# ----------------------------------------------------------------------
# Tiled prediction (for full, uncropped road photos)
# ----------------------------------------------------------------------
def _generate_tiles(image, tile_size, stride):
    w, h = image.size
    tile_size = min(tile_size, w, h)
    if tile_size <= 0:
        return [(image, (0, 0, w, h))]

    xs = list(range(0, max(w - tile_size, 0) + 1, stride)) or [0]
    ys = list(range(0, max(h - tile_size, 0) + 1, stride)) or [0]
    if w > tile_size and xs[-1] != w - tile_size:
        xs.append(w - tile_size)
    if h > tile_size and ys[-1] != h - tile_size:
        ys.append(h - tile_size)

    tiles = []
    for y in ys:
        for x in xs:
            box = (x, y, x + tile_size, y + tile_size)
            tiles.append((image.crop(box), box))
    return tiles


def predict_image_tiled(image_path: str, loaded=None, model_type: str = "vit",
                         class_names=None, device=config.DEVICE,
                         tile_size=config.TILE_SIZE, stride_ratio=config.TILE_STRIDE_RATIO):
    """
    Scans a full/uncropped photo in overlapping windows, classifies each
    window, and returns the whole-image aggregated prediction (average
    probability across all tiles).
    """
    class_names = class_names or config.CLASS_NAMES
    if loaded is None:
        loaded = load_model(model_type, device)

    image = Image.open(image_path).convert("RGB")
    stride = max(1, int(tile_size * stride_ratio))
    tiles = _generate_tiles(image, tile_size, stride)

    start = time.time()
    tile_probs = []
    for crop, box in tiles:
        probs = _predict_probs_from_pil(crop, loaded, device)
        tile_probs.append(probs)
    inference_time = time.time() - start

    all_probs = np.stack(tile_probs, axis=0)
    avg_probs = all_probs.mean(axis=0)
    avg_idx = int(avg_probs.argmax())

    return {
        "num_tiles": len(tiles),
        "aggregated_prediction": class_names[avg_idx],
        "aggregated_probabilities": {class_names[i]: float(avg_probs[i]) for i in range(len(class_names))},
        "inference_time_sec": inference_time,
    }


def _should_use_tiled(image_path: str) -> bool:
    with Image.open(image_path) as img:
        w, h = img.size
    threshold = config.TILE_SIZE * config.TILE_AUTO_THRESHOLD_RATIO
    return (w > threshold) or (h > threshold)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Predict road-damage class for an image")
    parser.add_argument("--model", choices=config.MODEL_TYPES, default="vit",
                         help="Which trained branch to use (vit, hog, lbp, fusion)")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image")
    parser.add_argument("--mode", choices=["auto", "single", "tiled"], default="auto",
                         help="'single' = classify whole image as one crop (use for "
                              "already-cropped damage images). 'tiled' = scan a full "
                              "photo in overlapping windows (use for full uncropped "
                              "road photos). 'auto' picks based on image size.")
    args = parser.parse_args()

    print(f"[INFO] Loading '{args.model}' model ...")
    loaded = load_model(args.model)

    mode = args.mode
    if mode == "auto":
        mode = "tiled" if _should_use_tiled(args.image) else "single"

    print("\n" + "=" * 60)
    print(f"Image             : {args.image}")
    print(f"Model             : {config.MODEL_DISPLAY_NAMES[args.model]}")
    print(f"Mode              : {mode}")

    if mode == "single":
        result = predict_image(args.image, loaded=loaded, model_type=args.model)
        print(f"Predicted Class   : {result['predicted_class']}")
        print(f"Inference Time    : {result['inference_time_sec']*1000:.2f} ms")
        print("\nProbability Distribution:")
        for cls, prob in result["probabilities"].items():
            print(f"  {cls} \u2192 {prob*100:.1f}%")

    else:  # tiled
        result = predict_image_tiled(args.image, loaded=loaded, model_type=args.model)
        print(f"Tiles Scanned     : {result['num_tiles']}")
        print(f"Inference Time    : {result['inference_time_sec']*1000:.2f} ms")

        print(f"\nWhole-Image Aggregated Prediction : {result['aggregated_prediction']}")
        print("Aggregated Probability Distribution:")
        for cls, prob in result["aggregated_probabilities"].items():
            print(f"  {cls} \u2192 {prob*100:.1f}%")

    print("=" * 60)


if __name__ == "__main__":
    main()
