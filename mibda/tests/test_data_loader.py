"""Tests for src/data_loader.py."""

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.data_loader import sample_data

PAYSIM_SCHEMA = StructType(
    [
        StructField("step", IntegerType(), True),
        StructField("type", StringType(), True),
        StructField("amount", DoubleType(), True),
        StructField("nameOrig", StringType(), True),
        StructField("oldbalanceOrg", DoubleType(), True),
        StructField("newbalanceOrig", DoubleType(), True),
        StructField("nameDest", StringType(), True),
        StructField("oldbalanceDest", DoubleType(), True),
        StructField("newbalanceDest", DoubleType(), True),
        StructField("isFraud", IntegerType(), True),
        StructField("isFlaggedFraud", IntegerType(), True),
    ]
)

SAMPLE_ROWS = [
    (1, "PAYMENT", 9839.64, "C1231006815", 170136.0, 160296.36, "M1979787155", 0.0, 0.0, 0, 0),
    (1, "TRANSFER", 181.0, "C1305486145", 181.0, 0.0, "C553264065", 0.0, 0.0, 1, 0),
    (1, "CASH_OUT", 181.0, "C840083671", 181.0, 0.0, "C38997010", 21182.0, 0.0, 1, 0),
    (1, "PAYMENT", 11668.14, "C2048537720", 41554.0, 29885.86, "M1230701703", 0.0, 0.0, 0, 0),
    (1, "DEBIT", 5337.77, "C712410124", 41720.0, 36382.23, "C195600860", 41898.0, 40348.79, 0, 0),
]


def _build_sample_df(spark):
    return spark.createDataFrame(SAMPLE_ROWS, schema=PAYSIM_SCHEMA)


def test_schema_has_eleven_columns(spark):
    df = _build_sample_df(spark)
    assert len(df.columns) == 11
    assert set(df.columns) == {
        "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
    }


def test_sample_data_preserves_schema(spark):
    df = _build_sample_df(spark)
    sampled = sample_data(df, fraction=0.5, seed=1)
    assert sampled.columns == df.columns
    assert sampled.schema == df.schema


def test_sample_data_reduces_row_count(spark):
    big_rows = SAMPLE_ROWS * 100
    df = spark.createDataFrame(big_rows, schema=PAYSIM_SCHEMA)
    sampled = sample_data(df, fraction=0.2, seed=42)
    assert sampled.count() < df.count()
