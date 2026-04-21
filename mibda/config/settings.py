"""Central configuration for the Fraud Detection System."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

RAW_DATA_PATH = DATA_DIR / "PS_20174392719_1491204439457_log.csv"
TRAINED_MODEL_PATH = MODEL_DIR / "fraud_rf_pipeline"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
EDA_CHARTS_DIR = OUTPUT_DIR / "eda_charts"

# ── Spark Configuration ───────────────────────────────────────────────────
SPARK_APP_NAME = "FraudDetection"
SPARK_MASTER = "local[*]"
SPARK_DRIVER_MEMORY = "4g"
SPARK_SHUFFLE_PARTITIONS = 8

# ── Data Processing ──────────────────────────────────────────────────────
SAMPLE_FRACTION = 0.12
RANDOM_SEED = 42
TRAIN_RATIO = 0.8

# ── Feature Engineering ──────────────────────────────────────────────────
LABEL_COL = "isFraud"
CATEGORICAL_COL = "type"
INDEXED_COL = "type_indexed"
COLUMNS_TO_DROP = ["nameOrig", "nameDest", "isFlaggedFraud"]

FEATURE_COLS = [
    "step",
    "type_indexed",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "errorbalanceOrig",
    "errorbalanceDest",
]

# ── Model Hyperparameters ────────────────────────────────────────────────
RF_NUM_TREES = 40
RF_MAX_DEPTH = 7
RF_LABEL_COL = "isFraud"
RF_FEATURES_COL = "features"
RF_PREDICTION_COL = "prediction"

# ── Streamlit ────────────────────────────────────────────────────────────
PAGE_TITLE = "Fraud Detection System"
PAGE_ICON = "🔍"

# ── Transaction Types (for prediction form) ──────────────────────────────
TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
