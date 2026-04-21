"""Spark session factory."""

from pyspark.sql import SparkSession
from config.settings import (
    SPARK_APP_NAME, SPARK_MASTER, SPARK_DRIVER_MEMORY, SPARK_SHUFFLE_PARTITIONS,
)


def get_or_create_spark(app_name: str = SPARK_APP_NAME) -> SparkSession:
    """Create or retrieve an existing Spark session."""
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(SPARK_MASTER)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", str(SPARK_SHUFFLE_PARTITIONS))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def stop_spark(spark: SparkSession) -> None:
    """Gracefully stop the Spark session."""
    spark.stop()
