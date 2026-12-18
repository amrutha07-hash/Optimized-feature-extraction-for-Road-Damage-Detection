"""
train_lbp.py

Trains the LBP branch (LBP features -> MLP classifier).
Thin wrapper around train_features.py.

Usage:
    python train_lbp.py
"""
from train_features import main

if __name__ == "__main__":
    main("lbp")
