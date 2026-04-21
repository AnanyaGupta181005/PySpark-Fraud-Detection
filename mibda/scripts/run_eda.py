"""Entry point: run exploratory data analysis and generate charts."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.spark_session import get_or_create_spark, stop_spark
from src.data_loader import load_and_sample
from src.eda import compute_fraud_stats, transaction_type_distribution, fraud_by_type, generate_eda_charts


def main():
    print("=" * 60)
    print("  FRAUD DETECTION — Exploratory Data Analysis")
    print("=" * 60)

    spark = get_or_create_spark("FraudDetection-EDA")
    df = load_and_sample(spark)

    # 1. Fraud Statistics
    print("\n--- Fraud Statistics ---")
    stats = compute_fraud_stats(df)
    print(f"  Total Transactions : {stats['total_transactions']:,}")
    print(f"  Fraud Count        : {stats['fraud_count']:,}")
    print(f"  Fraud Percentage   : {stats['fraud_percentage']}%")

    # 2. Transaction Type Distribution
    print("\n--- Transaction Type Distribution ---")
    type_dist = transaction_type_distribution(df)
    print(type_dist.to_string(index=False))

    # 3. Fraud by Type
    print("\n--- Fraud by Transaction Type ---")
    fraud_dist = fraud_by_type(df)
    print(fraud_dist.to_string(index=False))

    # 4. Generate Charts
    print("\n--- Generating EDA Charts ---")
    paths = generate_eda_charts(df)
    for p in paths:
        print(f"  Saved: {p}")

    stop_spark(spark)
    print("\nEDA complete!")


if __name__ == "__main__":
    main()
