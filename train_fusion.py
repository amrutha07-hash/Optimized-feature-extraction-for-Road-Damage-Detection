"""
train_fusion.py

Trains the Fusion branch ([ViT + HOG + LBP] concatenated features
-> MLP classifier). For best results, run train_vit.py BEFORE this,
so the fusion branch uses fine-tuned (not just ImageNet-pretrained)
ViT features.
Thin wrapper around train_features.py.

Usage:
    python train_fusion.py
"""
from train_features import main

if __name__ == "__main__":
    main("fusion")
