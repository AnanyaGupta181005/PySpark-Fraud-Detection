"""Entry point: train the fraud detection model."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.train import train_and_evaluate


def main():
    print("=" * 60)
    print("  FRAUD DETECTION — Model Training")
    print("=" * 60)
    metrics = train_and_evaluate()
    print("\n--- Full Classification Report ---")
    print(metrics["classification_report"])


if __name__ == "__main__":
    main()
