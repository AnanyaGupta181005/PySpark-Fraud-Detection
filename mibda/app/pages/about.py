"""About page: project description, dataset info, tech stack."""

import streamlit as st


def render() -> None:
    st.title("ℹ️ About This Project")
    st.markdown("---")

    st.markdown(
        """
        ### 🎯 Problem
        Mobile money services process millions of transactions daily, but roughly **0.13%**
        are fraudulent. A model that simply predicts *"not fraud"* for everything would score
        **99.87% accuracy** — and catch zero criminals. We need to catch fraud specifically,
        at scale, on a laptop.

        ### 📦 Dataset
        **PaySim** — a synthetic mobile money dataset simulating real M-Pesa-style
        transactions in an African country.

        - ~6.3 million transactions
        - 11 columns per record
        - ~8,200 labeled fraud cases (~0.13%)
        - 5 transaction types: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER

        ### 🏗️ Pipeline
        """
    )

    st.code(
        """
        PaySim CSV (6.3M rows)
                │
                ▼
        PySpark load + cache + 12% stratified sample (~764K rows)
                │
                ▼
        Feature Engineering
            ├── errorbalanceOrig = newbalanceOrig + amount - oldbalanceOrg
            ├── errorbalanceDest = oldbalanceDest + amount - newbalanceDest
            └── drop nameOrig, nameDest, isFlaggedFraud
                │
                ▼
        Stratified 80/20 train/test split (preserves 0.13% fraud ratio)
                │
                ▼
        ML Pipeline
            ├── StringIndexer   → encode 'type'
            ├── VectorAssembler → 9 features → single vector column
            └── RandomForest    → 40 trees, max depth 7
                │
                ▼
        Evaluate (Spark metrics + sklearn per-class metrics)
                │
                ▼
        Save model + metrics.json
        """,
        language="text",
    )

    st.markdown("### 🛠️ Tech Stack")
    st.table(
        {
            "Layer": [
                "Big Data Engine",
                "ML Library",
                "Classifier",
                "Frontend",
                "Visualization",
                "Metrics",
            ],
            "Tool": [
                "Apache Spark (PySpark, local[*])",
                "Spark MLlib",
                "Random Forest (40 trees, depth 7)",
                "Streamlit",
                "Matplotlib · Seaborn · Plotly",
                "Spark Evaluators · scikit-learn",
            ],
        }
    )

    st.markdown("### ⚡ Why PySpark?")
    st.markdown(
        """
        Pandas struggles with 6+ million rows on a laptop. Spark uses **all CPU cores**
        in parallel, processes data in **partitions**, and ships with **MLlib** —
        a built-in ML library designed for large-scale data. Running in `local[*]`
        mode gets us distributed semantics without a cluster.
        """
    )

    st.markdown("### 🧠 Why Random Forest?")
    st.markdown(
        """
        - Handles both numeric and categorical features well
        - Resistant to overfitting (40 trees average out noise)
        - Works reasonably on imbalanced data
        - Fast to train on a laptop compared to deep learning
        - The **error-balance features** are such strong fraud signals that a tree-based
          model picks them up almost immediately
        """
    )
