"""Spark model loader and prediction functions (batch + single)."""

import os
import sys
import tempfile
from typing import Tuple

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pyspark.ml import PipelineModel
from pyspark.sql import Row, SparkSession

from config.settings import TRAINED_MODEL_PATH
from src.feature_engineering import prepare_features
from src.spark_session import get_or_create_spark


@st.cache_resource(show_spinner="Starting Spark and loading model...")
def load_model() -> Tuple[SparkSession, PipelineModel]:
    """Load Spark session and trained PipelineModel once per Streamlit session."""
    spark = get_or_create_spark("FraudDetection-App")
    model = PipelineModel.load(str(TRAINED_MODEL_PATH))
    return spark, model


def _extract_fraud_probability(probability_col) -> float:
    """Pull the fraud-class probability out of Spark's DenseVector probability column."""
    try:
        return float(probability_col[1])
    except (TypeError, IndexError):
        return 0.0


def predict_batch(uploaded_file) -> pd.DataFrame:
    """Run the trained pipeline on an uploaded CSV and return a pandas DataFrame.

    Expects the uploaded CSV to have the same columns as PaySim.
    """
    spark, model = load_model()

    with tempfile.NamedTemporaryFile(mode="wb", suffix=".csv", delete=False) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        raw_df = spark.read.csv(tmp_path, header=True, inferSchema=True)
        prepared = prepare_features(raw_df)
        predictions = model.transform(prepared)

        pdf = predictions.select(
            "step", "type", "amount",
            "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest",
            "prediction", "probability",
        ).toPandas()

        pdf["fraud_probability"] = pdf["probability"].apply(_extract_fraud_probability)
        pdf["prediction"] = pdf["prediction"].astype(int)
        pdf["result"] = pdf["prediction"].map({0: "Normal", 1: "FRAUD"})
        pdf = pdf.drop(columns=["probability"])
        return pdf
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def predict_single(transaction: dict) -> Tuple[int, float]:
    """Run the trained pipeline on a single transaction dict.

    Returns (prediction, fraud_probability).
    """
    spark, model = load_model()

    row = Row(
        step=int(transaction["step"]),
        type=str(transaction["type"]),
        amount=float(transaction["amount"]),
        nameOrig="C_PREDICT",
        oldbalanceOrg=float(transaction["oldbalanceOrg"]),
        newbalanceOrig=float(transaction["newbalanceOrig"]),
        nameDest="M_PREDICT",
        oldbalanceDest=float(transaction["oldbalanceDest"]),
        newbalanceDest=float(transaction["newbalanceDest"]),
        isFraud=0,
        isFlaggedFraud=0,
    )
    df = spark.createDataFrame([row])
    prepared = prepare_features(df)
    result = model.transform(prepared).select("prediction", "probability").collect()[0]

    prediction = int(result["prediction"])
    fraud_prob = _extract_fraud_probability(result["probability"])
    return prediction, fraud_prob
