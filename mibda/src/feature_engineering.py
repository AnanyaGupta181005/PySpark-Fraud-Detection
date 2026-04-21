"""Feature engineering: error-balance features, column transforms."""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.ml.feature import StringIndexer
from config.settings import CATEGORICAL_COL, INDEXED_COL, COLUMNS_TO_DROP


def add_error_balance_features(df: DataFrame) -> DataFrame:
    """Add errorbalanceOrig and errorbalanceDest columns."""
    df = df.withColumn(
        "errorbalanceOrig",
        F.col("newbalanceOrig") + F.col("amount") - F.col("oldbalanceOrg"),
    )
    df = df.withColumn(
        "errorbalanceDest",
        F.col("oldbalanceDest") + F.col("amount") - F.col("newbalanceDest"),
    )
    return df


def drop_irrelevant_columns(df: DataFrame, columns: list[str] = COLUMNS_TO_DROP) -> DataFrame:
    """Drop nameOrig, nameDest, isFlaggedFraud."""
    return df.drop(*columns)


def create_string_indexer() -> StringIndexer:
    """Create unfitted StringIndexer for transaction type column."""
    return StringIndexer(
        inputCol=CATEGORICAL_COL,
        outputCol=INDEXED_COL,
        handleInvalid="keep",
    )


def prepare_features(df: DataFrame) -> DataFrame:
    """Full feature prep: add error-balance features + drop irrelevant columns.

    Must be called identically during training and prediction.
    StringIndexer is NOT applied here — it lives inside the ML Pipeline.
    """
    df = add_error_balance_features(df)
    df = drop_irrelevant_columns(df)
    return df
