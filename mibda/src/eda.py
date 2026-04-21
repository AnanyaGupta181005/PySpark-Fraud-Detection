"""Exploratory Data Analysis computations and chart generation."""

import os
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from config.settings import EDA_CHARTS_DIR


def compute_fraud_stats(df: DataFrame) -> dict:
    """Compute high-level fraud statistics."""
    total = df.count()
    fraud_count = df.filter(F.col("isFraud") == 1).count()
    fraud_pct = round((fraud_count / total) * 100, 4)
    return {
        "total_transactions": total,
        "fraud_count": fraud_count,
        "fraud_percentage": fraud_pct,
    }


def transaction_type_distribution(df: DataFrame) -> pd.DataFrame:
    """Get count and percentage of each transaction type."""
    type_counts = (
        df.groupBy("type")
        .agg(F.count("*").alias("count"))
        .orderBy(F.desc("count"))
    )
    pdf = type_counts.toPandas()
    pdf["percentage"] = round(pdf["count"] / pdf["count"].sum() * 100, 2)
    return pdf


def fraud_by_type(df: DataFrame) -> pd.DataFrame:
    """Get fraud count and fraud rate per transaction type."""
    result = (
        df.groupBy("type")
        .agg(
            F.count("*").alias("total"),
            F.sum("isFraud").alias("fraud_count"),
        )
        .withColumn("fraud_rate", F.round(F.col("fraud_count") / F.col("total") * 100, 4))
        .orderBy(F.desc("fraud_count"))
    )
    return result.toPandas()


def generate_eda_charts(df: DataFrame, output_dir: str = str(EDA_CHARTS_DIR)) -> list[str]:
    """Generate and save 4 EDA charts as PNG files."""
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = []
    sns.set_theme(style="whitegrid")

    # Chart 1: Transaction Type Distribution
    type_pdf = transaction_type_distribution(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=type_pdf, x="type", y="count", palette="viridis", ax=ax)
    ax.set_title("Transaction Type Distribution", fontsize=16, fontweight="bold")
    ax.set_xlabel("Transaction Type", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    for i, row in type_pdf.iterrows():
        ax.text(i, row["count"], f'{row["percentage"]}%', ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "01_transaction_type_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_paths.append(path)

    # Chart 2: Fraud vs Non-Fraud Pie Chart
    stats = compute_fraud_stats(df)
    fig, ax = plt.subplots(figsize=(8, 8))
    labels = ["Non-Fraud", "Fraud"]
    sizes = [stats["total_transactions"] - stats["fraud_count"], stats["fraud_count"]]
    colors = ["#2ecc71", "#e74c3c"]
    explode = (0, 0.1)
    ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct="%1.3f%%",
           shadow=True, startangle=140, textprops={"fontsize": 13})
    ax.set_title("Fraud vs Non-Fraud Transactions", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "02_fraud_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_paths.append(path)

    # Chart 3: Fraud by Transaction Type
    fraud_pdf = fraud_by_type(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=fraud_pdf, x="type", y="fraud_count", palette="Reds_r", ax=ax)
    ax.set_title("Fraud Count by Transaction Type", fontsize=16, fontweight="bold")
    ax.set_xlabel("Transaction Type", fontsize=12)
    ax.set_ylabel("Fraud Count", fontsize=12)
    for i, row in fraud_pdf.iterrows():
        ax.text(i, row["fraud_count"], f'{row["fraud_rate"]}%', ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "03_fraud_by_type.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_paths.append(path)

    # Chart 4: Transaction Amount Distribution (log scale)
    amount_pdf = df.select("amount").sample(fraction=0.01, seed=42).toPandas()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(amount_pdf["amount"], bins=50, color="#3498db", edgecolor="black", alpha=0.7)
    ax.set_title("Transaction Amount Distribution", fontsize=16, fontweight="bold")
    ax.set_xlabel("Amount", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_yscale("log")
    plt.tight_layout()
    path = os.path.join(output_dir, "04_amount_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_paths.append(path)

    return saved_paths
