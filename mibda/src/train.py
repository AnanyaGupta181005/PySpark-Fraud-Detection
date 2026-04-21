"""Training orchestrator: load, prepare, split, fit, evaluate, save."""

import time
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from src.spark_session import get_or_create_spark, stop_spark
from src.data_loader import load_and_sample
from src.feature_engineering import prepare_features
from src.model_pipeline import build_pipeline
from src.evaluate import compute_spark_metrics, compute_sklearn_report, save_metrics
from config.settings import LABEL_COL, TRAIN_RATIO, RANDOM_SEED, TRAINED_MODEL_PATH, METRICS_PATH


def stratified_split(
    df: DataFrame,
    label_col: str = LABEL_COL,
    train_ratio: float = TRAIN_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[DataFrame, DataFrame]:
    """Split data while preserving class distribution (stratified)."""
    fraud_df = df.filter(F.col(label_col) == 1)
    normal_df = df.filter(F.col(label_col) == 0)

    fraud_train, fraud_test = fraud_df.randomSplit([train_ratio, 1 - train_ratio], seed=seed)
    normal_train, normal_test = normal_df.randomSplit([train_ratio, 1 - train_ratio], seed=seed)

    train_df = normal_train.union(fraud_train)
    test_df = normal_test.union(fraud_test)

    return train_df, test_df


def train_and_evaluate() -> dict:
    """Full training pipeline: load -> prepare -> split -> fit -> evaluate -> save."""
    start_time = time.time()

    print("[1/8] Starting Spark session...")
    spark = get_or_create_spark("FraudDetection-Training")

    print("[2/8] Loading and sampling data...")
    raw_df = load_and_sample(spark)
    print(f"      Sampled rows: {raw_df.count():,}")

    print("[3/8] Engineering features...")
    prepared_df = prepare_features(raw_df)

    print("[4/8] Stratified train/test split...")
    train_df, test_df = stratified_split(prepared_df)
    train_count = train_df.count()
    test_count = test_df.count()
    train_fraud = train_df.filter(F.col(LABEL_COL) == 1).count()
    test_fraud = test_df.filter(F.col(LABEL_COL) == 1).count()
    print(f"      Train: {train_count:,} rows ({train_fraud} fraud)")
    print(f"      Test:  {test_count:,} rows ({test_fraud} fraud)")

    print("[5/8] Building ML Pipeline...")
    pipeline = build_pipeline()
    print("[6/8] Training model (RandomForest: 40 trees, depth 7)...")
    model = pipeline.fit(train_df)

    print("[7/8] Evaluating on test set...")
    predictions = model.transform(test_df)

    spark_metrics = compute_spark_metrics(predictions)
    sklearn_metrics = compute_sklearn_report(predictions)

    all_metrics = {**spark_metrics, **sklearn_metrics}

    print(f"\n      Accuracy:         {spark_metrics['accuracy']}")
    print(f"      AUC-ROC:          {spark_metrics['auc_roc']}")
    print(f"      Fraud Precision:  {sklearn_metrics['fraud_precision']}")
    print(f"      Fraud Recall:     {sklearn_metrics['fraud_recall']}")
    print(f"      Fraud F1:         {sklearn_metrics['fraud_f1']}")

    print("\n[8/8] Saving model and metrics...")
    model.write().overwrite().save(str(TRAINED_MODEL_PATH))
    print(f"      Model saved to: {TRAINED_MODEL_PATH}")
    save_metrics(all_metrics)
    print(f"      Metrics saved to: {METRICS_PATH}")

    elapsed = round(time.time() - start_time, 1)
    print(f"\nTraining complete in {elapsed}s")

    stop_spark(spark)
    return all_metrics
