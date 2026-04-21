"""Model evaluation: Spark metrics + sklearn per-class metrics."""

import json
import os
from pyspark.sql import DataFrame
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator,
)
from sklearn.metrics import classification_report, confusion_matrix
from config.settings import RF_LABEL_COL, RF_PREDICTION_COL, METRICS_PATH


def compute_spark_metrics(predictions: DataFrame) -> dict:
    """Compute aggregate metrics using PySpark evaluators."""
    mc_evaluator = MulticlassClassificationEvaluator(
        labelCol=RF_LABEL_COL, predictionCol=RF_PREDICTION_COL
    )

    metrics = {}
    for metric_name in ["accuracy", "weightedPrecision", "weightedRecall", "f1"]:
        mc_evaluator.setMetricName(metric_name)
        metrics[metric_name] = round(mc_evaluator.evaluate(predictions), 4)

    bin_evaluator = BinaryClassificationEvaluator(
        labelCol=RF_LABEL_COL, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    metrics["auc_roc"] = round(bin_evaluator.evaluate(predictions), 4)

    return metrics


def compute_sklearn_report(predictions: DataFrame) -> dict:
    """Compute per-class metrics using sklearn (especially fraud class)."""
    pdf = predictions.select(RF_LABEL_COL, RF_PREDICTION_COL).toPandas()
    y_true = pdf[RF_LABEL_COL].values
    y_pred = pdf[RF_PREDICTION_COL].astype(int).values

    report_str = classification_report(y_true, y_pred, target_names=["Normal", "Fraud"])
    report_dict = classification_report(y_true, y_pred, target_names=["Normal", "Fraud"], output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "classification_report": report_str,
        "confusion_matrix": cm.tolist(),
        "fraud_precision": round(report_dict["Fraud"]["precision"], 4),
        "fraud_recall": round(report_dict["Fraud"]["recall"], 4),
        "fraud_f1": round(report_dict["Fraud"]["f1-score"], 4),
        "normal_precision": round(report_dict["Normal"]["precision"], 4),
        "normal_recall": round(report_dict["Normal"]["recall"], 4),
        "normal_f1": round(report_dict["Normal"]["f1-score"], 4),
    }


def save_metrics(metrics: dict, path: str = str(METRICS_PATH)) -> None:
    """Save metrics dict to JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def load_metrics(path: str = str(METRICS_PATH)) -> dict:
    """Load metrics dict from JSON file."""
    with open(path, "r") as f:
        return json.load(f)
