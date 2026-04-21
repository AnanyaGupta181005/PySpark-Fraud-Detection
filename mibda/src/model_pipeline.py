"""ML Pipeline construction: StringIndexer -> VectorAssembler -> RandomForest."""

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from config.settings import (
    CATEGORICAL_COL, INDEXED_COL, FEATURE_COLS,
    RF_NUM_TREES, RF_MAX_DEPTH, RF_LABEL_COL, RF_FEATURES_COL,
)


def build_pipeline() -> Pipeline:
    """Construct the 3-stage ML Pipeline."""
    string_indexer = StringIndexer(
        inputCol=CATEGORICAL_COL,
        outputCol=INDEXED_COL,
        handleInvalid="keep",
    )

    vector_assembler = VectorAssembler(
        inputCols=FEATURE_COLS,
        outputCol=RF_FEATURES_COL,
        handleInvalid="skip",
    )

    random_forest = RandomForestClassifier(
        numTrees=RF_NUM_TREES,
        maxDepth=RF_MAX_DEPTH,
        labelCol=RF_LABEL_COL,
        featuresCol=RF_FEATURES_COL,
        seed=42,
    )

    return Pipeline(stages=[string_indexer, vector_assembler, random_forest])
