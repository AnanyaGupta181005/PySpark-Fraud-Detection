# Scalable Fraud Detection System

A practical and scalable fraud detection system for mobile money / financial transactions built with **Apache Spark (PySpark)** and **Streamlit**.

## Key Features

- **Big Data Processing** — PySpark local[*] mode utilizing all CPU cores
- **Exploratory Data Analysis** — Transaction distribution, fraud patterns, visual charts
- **Feature Engineering** — Error-balance features, categorical encoding via StringIndexer
- **Class Imbalance Handling** — Stratified sampling preserving ~0.13% fraud ratio
- **ML Pipeline** — Random Forest Classifier (40 trees, max depth 7) with full PySpark Pipeline
- **Model Evaluation** — Accuracy, Precision, Recall, F1, AUC + fraud-specific metrics
- **Web Interface** — Streamlit app with batch CSV prediction, single transaction form, performance dashboard
- **Laptop-Friendly** — 12% data sampling, lightweight model params, memory-efficient processing

## Dataset

[PaySim Synthetic Mobile Money Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1) — ~6 million transactions, ~0.13% fraudulent.

Download the CSV and place it in the `data/` directory as:
```
data/PS_20174392719_1491204439457_log.csv
```

## Prerequisites

- Python 3.10+
- Java 11+ (required by PySpark)

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Run Exploratory Data Analysis
```bash
python -m scripts.run_eda
```
Generates EDA charts in `outputs/eda_charts/`.

### 2. Train the Model
```bash
python -m scripts.run_training
```
Saves trained model to `models/fraud_rf_pipeline/` and metrics to `outputs/metrics.json`.

### 3. Launch the Web App
```bash
streamlit run app/app.py
```
Navigate the sidebar: **Home** (EDA dashboard), **Predict** (batch/single prediction), **Results** (model metrics), **About** (project info).

## Demo

A ready-to-use sample file `data/demo_sample.csv` (50 rows: 40 normal + 10 real fraud cases) is generated for quick demos. With the app running:

**Batch demo**
1. Click **🔍 Predict** → **📂 Batch (CSV)** tab
2. Upload `data/demo_sample.csv`
3. The model flags all 10 fraud rows in red with fraud probabilities, and you can download the scored CSV

**Single-transaction demo — Normal (balances match):**
| Field | Value |
|---|---|
| Type | `TRANSFER` |
| Amount | `10000` |
| Old Balance (Sender) | `50000` |
| New Balance (Sender) | `40000` |
| Old Balance (Receiver) | `0` |
| New Balance (Receiver) | `10000` |

**Single-transaction demo — Fraud (receiver balance doesn't update):**
| Field | Value |
|---|---|
| Type | `TRANSFER` |
| Amount | `181` |
| Old Balance (Sender) | `181` |
| New Balance (Sender) | `0` |
| Old Balance (Receiver) | `0` |
| New Balance (Receiver) | `0` |

To regenerate the sample CSV from your PaySim file:
```bash
python -c "
import csv
from pathlib import Path
src = Path('data/PS_20174392719_1491204439457_log.csv')
out = Path('data/demo_sample.csv')
fraud, normal = [], []
with open(src) as f:
    reader = csv.reader(f); header = next(reader)
    for row in reader:
        if row[9] == '1' and len(fraud) < 10: fraud.append(row)
        elif row[9] == '0' and len(normal) < 40: normal.append(row)
        if len(fraud) >= 10 and len(normal) >= 40: break
with open(out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(header); w.writerows(normal + fraud)
"
```

## Project Structure

```
├── config/settings.py          # Central configuration
├── src/                        # PySpark core modules
│   ├── spark_session.py        # Spark session factory
│   ├── data_loader.py          # Data loading & sampling
│   ├── eda.py                  # Exploratory data analysis
│   ├── feature_engineering.py  # Feature engineering
│   ├── model_pipeline.py       # ML pipeline construction
│   ├── train.py                # Training orchestrator
│   └── evaluate.py             # Model evaluation
├── app/                        # Streamlit web application
│   ├── app.py                  # Entry point & page routing
│   ├── pages/                  # Page modules (home, predict, results, about)
│   ├── components/             # Reusable UI components
│   └── utils/                  # Prediction utilities
├── scripts/                    # Entry-point scripts
├── tests/                      # Unit tests
├── data/                       # Place dataset CSV here
├── models/                     # Saved trained models
└── outputs/                    # Metrics JSON, EDA charts
```

## Tech Stack

- **PySpark** — Distributed data processing & MLlib
- **Streamlit** — Web interface
- **scikit-learn** — Per-class evaluation metrics
- **Plotly / Matplotlib / Seaborn** — Visualizations
- **Pandas / NumPy** — Small-scale data handling

## Running Tests

```bash
python -m pytest tests/ -v
```
10 unit tests cover data loading, feature engineering math, and metrics I/O. Run in ~10 seconds with no dataset required.

## Troubleshooting

**`ModuleNotFoundError: No module named 'pyspark'` when running `streamlit run`**
The venv's console scripts (`streamlit`, `pip`) have shebangs hardcoded at creation time. If the project folder was renamed or copied, these scripts point to a non-existent path and silently fall through to your system Python. Fix: recreate the venv in place:
```bash
deactivate
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Workaround without rebuilding: invoke through the venv's python explicitly — `venv/bin/python -m streamlit run app/app.py`.

**Streamlit sidebar shows a second "pages" navigation**
Streamlit auto-discovers `app/pages/` and adds its own multi-page nav. This is disabled in `.streamlit/config.toml` via `showSidebarNavigation = false`. If you see duplicate nav, make sure that file exists.

**Spark `Could not find or load main class` or `UnsupportedClassVersionError`**
Java version mismatch. PySpark 3.5 works with Java 11 or 17 — not Java 8 or 21+.
