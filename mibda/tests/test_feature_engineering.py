"""Tests for src/feature_engineering.py."""

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.feature_engineering import (
    add_error_balance_features,
    drop_irrelevant_columns,
    prepare_features,
)

SCHEMA = StructType(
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

ROWS = [
    # Clean transaction: old=50000, send 10000, new=40000 → errorOrig = 40000+10000-50000 = 0
    #                    receiver old=0, +10000, new=10000 → errorDest = 0+10000-10000 = 0
    (1, "TRANSFER", 10000.0, "C1", 50000.0, 40000.0, "C2", 0.0, 10000.0, 0, 0),
    # Suspicious: sender's balance "missing" the deduction → errorOrig non-zero
    (1, "TRANSFER", 10000.0, "C3", 50000.0, 50000.0, "C4", 0.0, 0.0, 1, 0),
]


def test_error_balance_math_is_correct(spark):
    df = spark.createDataFrame(ROWS, schema=SCHEMA)
    result = add_error_balance_features(df).collect()

    clean = result[0]
    suspicious = result[1]

    # clean: 40000 + 10000 - 50000 = 0
    assert clean["errorbalanceOrig"] == 0.0
    # clean: 0 + 10000 - 10000 = 0
    assert clean["errorbalanceDest"] == 0.0

    # suspicious: 50000 + 10000 - 50000 = 10000
    assert suspicious["errorbalanceOrig"] == 10000.0
    # suspicious: 0 + 10000 - 0 = 10000
    assert suspicious["errorbalanceDest"] == 10000.0


def test_drop_irrelevant_columns_removes_three(spark):
    df = spark.createDataFrame(ROWS, schema=SCHEMA)
    dropped = drop_irrelevant_columns(df)
    assert "nameOrig" not in dropped.columns
    assert "nameDest" not in dropped.columns
    assert "isFlaggedFraud" not in dropped.columns
    assert len(dropped.columns) == len(df.columns) - 3


def test_prepare_features_output_shape(spark):
    df = spark.createDataFrame(ROWS, schema=SCHEMA)
    prepared = prepare_features(df)

    expected = {
        "step", "type", "amount",
        "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest",
        "errorbalanceOrig", "errorbalanceDest",
        "isFraud",
    }
    assert set(prepared.columns) == expected
    assert len(prepared.columns) == 10


def test_prepare_features_preserves_row_count(spark):
    df = spark.createDataFrame(ROWS, schema=SCHEMA)
    prepared = prepare_features(df)
    assert prepared.count() == df.count()
