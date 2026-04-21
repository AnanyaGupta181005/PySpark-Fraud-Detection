# Fraud Detection System — Detailed Explanation

This document explains everything about the project from the ground up — the problem, the dataset, every processing step, every decision, and the results. Reading this, anyone can understand and explain the entire system.

---

## 1. The Problem

Mobile money fraud is a serious and growing threat. Services like M-Pesa, PayTM, and similar platforms process millions of transactions daily. A tiny fraction of these are fraudulent — but even 0.1% of millions means thousands of victims.

**Two core challenges:**

1. **Scale**: We need to process millions of transactions efficiently. Traditional tools like pandas struggle with 6+ million rows on a laptop.
2. **Class Imbalance**: Out of every 1000 transactions, only about 1-2 are fraud. A naive model that just says "everything is normal" would be 99.87% accurate — but completely useless. We need a system that actually catches fraud.

---

## 2. The Dataset

We use the **PaySim Synthetic Mobile Money Dataset** — a simulation of real mobile money transactions based on actual transaction patterns from an African country.

**Key facts:**
- ~6.3 million total transactions
- 11 columns per transaction
- Only ~0.13% are fraudulent (about 8,213 out of 6.3 million)

**Column descriptions:**

| Column | Type | Description |
|--------|------|-------------|
| `step` | Integer | Unit of time (1 step = 1 hour, total 744 steps = 30 days) |
| `type` | String | Transaction type: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER |
| `amount` | Double | The transaction amount |
| `nameOrig` | String | Sender's unique ID (e.g., C1231006815) |
| `oldbalanceOrg` | Double | Sender's balance BEFORE the transaction |
| `newbalanceOrig` | Double | Sender's balance AFTER the transaction |
| `nameDest` | String | Receiver's unique ID |
| `oldbalanceDest` | Double | Receiver's balance BEFORE the transaction |
| `newbalanceDest` | Double | Receiver's balance AFTER the transaction |
| `isFraud` | Integer | 1 if fraudulent, 0 if normal — this is what we predict |
| `isFlaggedFraud` | Integer | A naive rule-based flag from the original system (flags transfers > 200,000) |

**Transaction types explained:**
- **CASH_IN**: Customer deposits cash into their account (like an ATM deposit)
- **CASH_OUT**: Customer withdraws cash from their account
- **TRANSFER**: Customer sends money to another customer
- **PAYMENT**: Customer pays a merchant
- **DEBIT**: Direct debit from account

---

## 3. Why PySpark? (Phase 1)

### The Problem with pandas
Loading 6.3 million rows with 11 columns in pandas uses ~2-3 GB of RAM. Operations like groupBy, filtering, and ML training on this size become slow on a laptop.

### How Spark Solves It
Apache Spark is a distributed computing framework. Even on a single laptop, it:
- Uses **all CPU cores** in parallel (`local[*]` mode — the `*` means "use every core")
- Processes data in **partitions** — splits the data into chunks and processes them simultaneously
- Uses **lazy evaluation** — doesn't compute anything until you actually need the result, which allows it to optimize the execution plan
- Has **MLlib** — a built-in machine learning library designed for large-scale data

### Our Spark Configuration
```
Master:             local[*]     → Use all CPU cores
Driver Memory:      4g           → 4 GB RAM for the driver process
Shuffle Partitions: 8            → Number of partitions when data is shuffled
Arrow Enabled:      true         → Fast conversion between Spark and pandas
```

### Data Sampling
Even with Spark, training an ML model on 6.3 million rows on a laptop takes a long time. We sample **12%** of the data:
- 6,300,000 × 0.12 = **~764,000 rows**
- This is still large enough to train a meaningful model
- Preserves the natural fraud ratio (~0.13%)
- Training completes in ~30 seconds instead of 5+ minutes

### How Data Loading Works
```
Step 1: spark.read.csv() → Reads the CSV with automatic type inference
        (figures out that 'amount' is a Double, 'step' is an Integer, etc.)

Step 2: df.sample(fraction=0.12) → Randomly keeps 12% of rows

Step 3: df.cache() → Stores the sampled data in memory so subsequent
        operations don't re-read the CSV from disk
```

**Result**: 764,581 rows loaded and cached, ready for analysis.

---

## 4. Exploratory Data Analysis (Phase 2)

Before building any model, we need to understand the data. EDA answers: What does the data look like? Where is the fraud?

### Finding 1: Fraud is Extremely Rare
```
Total Transactions: 764,581
Fraud Count:        968
Fraud Percentage:   0.1266%
```
For every 1000 transactions, only about 1 is fraud. This is the class imbalance problem.

### Finding 2: Transaction Type Distribution
```
Type       Count    Percentage
CASH_OUT   269,510  35.25%
PAYMENT    258,239  33.78%
CASH_IN    167,630  21.92%
TRANSFER    64,256   8.40%
DEBIT        4,946   0.65%
```
CASH_OUT and PAYMENT dominate. TRANSFER is only 8.4% of transactions.

### Finding 3: Fraud Only Happens in Two Types
```
Type       Total    Fraud Count  Fraud Rate
TRANSFER   64,256   486          0.7563%
CASH_OUT   269,510  482          0.1788%
PAYMENT    258,239  0            0.0000%
DEBIT      4,946    0            0.0000%
CASH_IN    167,630  0            0.0000%
```

**This is a critical insight**: Fraud occurs ONLY in TRANSFER and CASH_OUT transactions. Zero fraud in PAYMENT, DEBIT, or CASH_IN. This makes sense:
- **TRANSFER**: Fraudster transfers victim's money to their own account
- **CASH_OUT**: Fraudster withdraws the stolen money as cash
- PAYMENT/CASH_IN/DEBIT don't involve moving money to another person's control

### Charts Generated
4 charts are saved as PNG files:
1. **Transaction Type Distribution** — bar chart showing CASH_OUT and PAYMENT dominate
2. **Fraud vs Non-Fraud** — pie chart showing the extreme 99.87% vs 0.13% split
3. **Fraud by Transaction Type** — bar chart confirming fraud only in TRANSFER and CASH_OUT
4. **Amount Distribution** — histogram showing most transactions are small amounts (log scale)

---

## 5. Feature Engineering (Phase 3)

Raw data isn't always useful for ML models. We need to create better features and remove noise.

### What We Remove (and Why)

| Column Dropped | Reason |
|----------------|--------|
| `nameOrig` | Unique sender ID — millions of unique values, no predictive pattern |
| `nameDest` | Unique receiver ID — same reason |
| `isFlaggedFraud` | This is a rule-based flag from the original system that flags transfers > 200,000. Including it would be "data leakage" — giving the model information it shouldn't have |

### What We Create: Error Balance Features

These are the most important engineered features. The idea is simple:

**In a legitimate transaction, the math should add up.**

For the **sender** (Origin):
```
errorbalanceOrig = newbalanceOrig + amount - oldbalanceOrg
```
- If someone had $50,000, sent $10,000, and now has $40,000 → error = 40000 + 10000 - 50000 = **0** (correct!)
- If the balances don't add up → something suspicious happened

For the **receiver** (Destination):
```
errorbalanceDest = oldbalanceDest + amount - newbalanceDest
```
- If receiver had $0, received $10,000, and now has $10,000 → error = 0 + 10000 - 10000 = **0** (correct!)
- If the receiver's balance doesn't reflect the incoming amount → suspicious

**Why these features matter:**
- In fraudulent transactions, balances often don't add up correctly
- The system might show a sender still has their original balance (to hide the fraud)
- Or the receiver's balance doesn't increase by the expected amount
- These discrepancies are strong fraud signals that the model can learn from

### Before vs After Feature Engineering
```
BEFORE: 11 columns
  step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
  nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud

AFTER: 10 columns
  step, type, amount, oldbalanceOrg, newbalanceOrig,
  oldbalanceDest, newbalanceDest, errorbalanceOrig,
  errorbalanceDest, isFraud
```
Removed 3 columns, added 2 = net reduction of 1 column, but much higher quality features.

### Why StringIndexer is NOT Applied Here

The `type` column is still a string (CASH_IN, CASH_OUT, etc.). ML models need numbers. We use PySpark's `StringIndexer` to convert it:
```
CASH_OUT → 0.0
PAYMENT  → 1.0
CASH_IN  → 2.0
TRANSFER → 3.0
DEBIT    → 4.0
```

But we don't apply this in the feature engineering step. Instead, it's the first stage of the ML Pipeline. Why? Because when we save the trained model, the Pipeline saves the StringIndexer's learned vocabulary with it. This means during prediction on new data, the model automatically knows that "TRANSFER" → 3.0 without us having to manually handle the mapping.

---

## 6. Handling Class Imbalance: Stratified Split (Phase 4)

### The Problem with Random Splitting
If we randomly split 764,581 rows into 80% train / 20% test:
- Train: ~611,665 rows
- Test: ~152,916 rows

Because fraud is only 0.13%, a random split might accidentally put most fraud cases in one set. We could end up with the test set having very few fraud cases, making evaluation unreliable.

### Stratified Split: The Solution
We split fraud and non-fraud **separately**, then combine:

```
1. Separate:  fraud_df (968 rows) | normal_df (763,613 rows)

2. Split each:
   fraud_train  (759 rows, 80%)  | fraud_test  (209 rows, 20%)
   normal_train (611,135 rows)   | normal_test (152,478 rows)

3. Combine:
   train_df = normal_train + fraud_train = 611,894 rows (759 fraud)
   test_df  = normal_test + fraud_test   = 152,687 rows (209 fraud)
```

Now both train and test have approximately the same fraud ratio (~0.13%). The model trains on representative data, and we evaluate on representative data.

---

## 7. The ML Pipeline (Phase 4)

### What is a Pipeline?
A PySpark Pipeline chains multiple data transformation and modeling steps into a single object. When you call `pipeline.fit(train_data)`, it runs all steps in order. When you call `model.transform(new_data)`, it applies all learned transformations + the model.

### Our 3-Stage Pipeline

```
Stage 1: StringIndexer
  Input:  "type" column (string: "CASH_OUT", "TRANSFER", etc.)
  Output: "type_indexed" column (numeric: 0.0, 1.0, 2.0, etc.)

  Maps each unique string to a number. The most frequent type gets 0,
  second most frequent gets 1, etc.

  handleInvalid="keep" means if a new/unseen type appears during
  prediction, it gets mapped to an extra index instead of crashing.

Stage 2: VectorAssembler
  Input:  9 separate feature columns
  Output: 1 "features" column (a dense vector of length 9)

  Combines: [step, type_indexed, amount, oldbalanceOrg, newbalanceOrig,
             oldbalanceDest, newbalanceDest, errorbalanceOrig, errorbalanceDest]
  Into:     features = DenseVector([1.0, 3.0, 62610.8, 79114.0, ...])

  PySpark ML models expect all features in a single vector column.

Stage 3: RandomForestClassifier
  Input:  "features" vector + "isFraud" label
  Output: "prediction" (0 or 1) + "probability" (confidence scores)

  Configuration:
    numTrees = 40    → 40 decision trees vote together
    maxDepth = 7     → Each tree can have at most 7 levels of decisions
    seed = 42        → Reproducible results
```

### How Random Forest Works (Simple Explanation)
1. **Create 40 decision trees**, each trained on a random subset of the data and features
2. Each tree learns rules like:
   - "If type is TRANSFER AND errorbalanceOrig > 0 AND amount > 100,000 → likely fraud"
   - "If type is PAYMENT → not fraud"
3. For a new transaction, all 40 trees vote
4. Majority vote wins (if 35 trees say fraud and 5 say normal → fraud)

**Why Random Forest?**
- Handles both numeric and categorical features well
- Resistant to overfitting (40 trees averaging out reduces noise)
- Works well with imbalanced data
- Fast to train compared to deep learning
- 40 trees with depth 7 is lightweight enough for a laptop

---

## 8. Model Evaluation (Phase 4)

### Why Accuracy Alone is Misleading
Our model achieved 100% accuracy. Sounds perfect, right? But consider:
- If a model just predicts "Normal" for everything → 99.87% accuracy (because 99.87% of data IS normal)
- Accuracy doesn't tell us if the model actually catches fraud

That's why we focus on **fraud-specific metrics**.

### Metrics Explained

**Confusion Matrix:**
```
                    Predicted Normal    Predicted Fraud
Actual Normal          152,478              0
Actual Fraud               1              208
```

Reading this:
- **152,478 True Negatives**: Normal transactions correctly identified as normal
- **208 True Positives**: Fraud transactions correctly caught
- **0 False Positives**: No normal transactions wrongly flagged as fraud
- **1 False Negative**: 1 fraud transaction that slipped through

**Precision (Fraud): 1.0 (100%)**
```
Precision = True Positives / (True Positives + False Positives)
          = 208 / (208 + 0) = 1.0
```
"When the model says FRAUD, how often is it actually fraud?"
Answer: 100% of the time. Zero false alarms.

**Recall (Fraud): 0.9952 (99.52%)**
```
Recall = True Positives / (True Positives + False Negatives)
       = 208 / (208 + 1) = 0.9952
```
"Out of all actual fraud, how much does the model catch?"
Answer: 99.52% — missed only 1 out of 209 fraud cases.

**F1-Score (Fraud): 0.9976 (99.76%)**
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
   = 2 × (1.0 × 0.9952) / (1.0 + 0.9952) = 0.9976
```
The harmonic mean of precision and recall. A balanced single metric.

**AUC-ROC: 0.9989**
Area Under the Receiver Operating Characteristic curve. Measures the model's ability to distinguish between fraud and non-fraud across all possible thresholds. 1.0 is perfect, 0.5 is random guessing. Our 0.9989 is near-perfect.

### Why Our Results Are So Good
- **Error-balance features** are extremely strong fraud signals — balance discrepancies directly indicate manipulation
- **Random Forest** with 40 trees is powerful enough to learn the patterns
- **PaySim is synthetic data** — the fraud patterns are cleaner than real-world data, which makes them easier to detect
- In real-world production, expect slightly lower numbers due to more sophisticated fraud patterns

### Two Types of Evaluation Used

**PySpark Evaluators** (run on Spark):
- Overall accuracy, weighted precision/recall/F1, AUC-ROC
- Fast, runs distributed, but only gives aggregate metrics

**sklearn Evaluators** (run on pandas):
- Per-class precision/recall/F1 (Normal vs Fraud separately)
- Confusion matrix
- We convert only the small test predictions (~152K rows) to pandas — this is safe and fast
- This gives us the fraud-specific metrics that matter most

---

## 9. Complete Data Flow Summary

```
PaySim CSV (6.3 million rows, 471 MB)
    │
    ▼
[Load with PySpark] spark.read.csv() with automatic type inference
    │
    ▼
[Sample 12%] → 764,581 rows (keeps ~968 fraud cases)
    │
    ▼
[Cache in memory] for fast repeated access
    │
    ▼
[Feature Engineering]
    ├── Add errorbalanceOrig = newbalanceOrig + amount - oldbalanceOrg
    ├── Add errorbalanceDest = oldbalanceDest + amount - newbalanceDest
    └── Drop nameOrig, nameDest, isFlaggedFraud
    │
    ▼
[Stratified Split 80/20]
    ├── Train: 611,894 rows (759 fraud)
    └── Test:  152,687 rows (209 fraud)
    │
    ▼
[ML Pipeline: fit on Train]
    ├── StringIndexer: "TRANSFER" → 3.0, "CASH_OUT" → 0.0, etc.
    ├── VectorAssembler: 9 columns → 1 feature vector
    └── RandomForest: 40 trees, max depth 7
    │
    ▼
[Predict on Test]
    │
    ▼
[Evaluate]
    ├── Accuracy:        100%
    ├── Fraud Precision:  100%     (zero false alarms)
    ├── Fraud Recall:    99.52%   (caught 208 of 209 frauds)
    ├── Fraud F1:        99.76%
    └── AUC-ROC:          0.9989
    │
    ▼
[Save]
    ├── Model  → models/fraud_rf_pipeline/
    └── Metrics → outputs/metrics.json
```

---

## 10. Project File Structure (Phase 1-4)

```
mibda/
├── config/
│   └── settings.py              # All constants: paths, Spark config, model params
├── src/
│   ├── spark_session.py         # Creates/manages Spark session
│   ├── data_loader.py           # Loads CSV, samples 12%, caches
│   ├── eda.py                   # Fraud stats, type distributions, chart generation
│   ├── feature_engineering.py   # Error-balance features, column dropping
│   ├── model_pipeline.py        # 3-stage Pipeline: StringIndexer→Assembler→RF
│   ├── evaluate.py              # Spark metrics + sklearn per-class metrics
│   └── train.py                 # Orchestrator: ties everything together
├── scripts/
│   ├── run_eda.py               # Entry point for EDA
│   └── run_training.py          # Entry point for training
├── data/
│   └── PS_20174392719_...csv    # PaySim dataset (not in git, 471 MB)
├── models/
│   └── fraud_rf_pipeline/       # Saved trained model (not in git)
├── outputs/
│   ├── metrics.json             # All evaluation metrics
│   └── eda_charts/              # 4 PNG charts from EDA
└── requirements.txt             # Python dependencies
```
