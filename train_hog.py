"""
train_hog.py

Trains the HOG branch (HOG features -> MLP classifier).
Thin wrapper around train_features.py.

Usage:
    python train_hog.py
"""
from train_features import main

if __name__ == "__main__":
    main("hog")
