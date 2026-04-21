"""Data loading and sampling utilities."""

from pyspark.sql import SparkSession, DataFrame
from config.settings import RAW_DATA_PATH, SAMPLE_FRACTION, RANDOM_SEED


def load_raw_data(spark: SparkSession, path: str = str(RAW_DATA_PATH)) -> DataFrame:
    """Load the raw PaySim CSV into a Spark DataFrame."""
    return spark.read.csv(path, header=True, inferSchema=True)


def sample_data(df: DataFrame, fraction: float = SAMPLE_FRACTION, seed: int = RANDOM_SEED) -> DataFrame:
    """Sample a fraction of the DataFrame for laptop-friendly processing."""
    return df.sample(fraction=fraction, seed=seed)


def load_and_sample(spark: SparkSession) -> DataFrame:
    """Load raw data, sample 12%, and cache the result."""
    raw_df = load_raw_data(spark)
    sampled_df = sample_data(raw_df)
    return sampled_df.cache()
