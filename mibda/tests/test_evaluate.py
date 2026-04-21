"""Tests for src/evaluate.py."""

import json
import os

import pytest

from src.evaluate import load_metrics, save_metrics


SAMPLE_METRICS = {
    "accuracy": 0.999,
    "weightedPrecision": 0.998,
    "weightedRecall": 0.999,
    "f1": 0.998,
    "auc_roc": 0.9875,
    "fraud_precision": 0.95,
    "fraud_recall": 0.88,
    "fraud_f1": 0.9133,
    "confusion_matrix": [[150000, 5], [12, 200]],
    "classification_report": "              precision    recall\n      Normal       1.00      1.00",
}


def test_save_and_load_metrics_round_trip(tmp_path):
    path = tmp_path / "metrics.json"
    save_metrics(SAMPLE_METRICS, path=str(path))

    loaded = load_metrics(path=str(path))
    assert loaded == SAMPLE_METRICS


def test_save_metrics_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "dir" / "metrics.json"
    save_metrics(SAMPLE_METRICS, path=str(path))

    assert path.exists()
    with open(path) as f:
        data = json.load(f)
    assert data["accuracy"] == SAMPLE_METRICS["accuracy"]


def test_load_metrics_raises_for_missing_file(tmp_path):
    path = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        load_metrics(path=str(path))
