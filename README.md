# Predictive Churn Intelligence System

A modular, explainable machine learning system designed to predict and analyze customer churn for retail banking divisions, built using the European Bank customer dataset (Unified Mentor Finance Analytics domain).

This project transitions banking customer retention from reactive outreach to proactive, risk-scored, and explainable intervention.

---

## 🚀 What It Does

1.  **Exploratory Data Analysis (EDA)**: Analyzes demographic and financial indicators to map structural churn triggers, such as the German market anomaly (32.44% churn) and the age-based risk rise (56.21% churn for ages 50-60).
2.  **Modular ML Pipeline**: Features data cleaning, robust feature engineering (relative assets, product density, engagement interactions), model training, and performance logging.
3.  **Advanced Model Comparison**: Compares Logistic Regression, Decision Trees, Random Forests, Gradient Boosting, and XGBoost classifiers. The **Random Forest** is selected as the production model with an **ROC-AUC of 0.8640**.
4.  **Operational Threshold Optimization**: Recommends shifting classification trigger threshold from **0.50 to 0.30**, boosting churn detection (Recall) from **44.23% to 62.16%** to capture risk.
5.  **Explainability Layer**: Uses **SHAP (SHapley Additive exPlanations)** values to generate global summary impacts, feature dependence plots, and per-customer waterfall contribution charts.
6.  **Interactive Streamlit Dashboard**: Running live on `localhost:8501`, featuring:
    *   *Executive Overview*: Churn distribution curves and toggles for global feature importances.
    *   *Risk Calculator*: Score client churn probabilities via interactive forms.
    *   *What-If Simulator*: Test real-time changes in churn probabilities when modifying account settings (active membership, product count).
    *   *Explainability Hub*: Visualizes global and local SHAP charts.

---

## 📂 Project Structure

```
Unified Mentor Project -2/
├── European_Bank.csv             # Raw client banking dataset
├── README.md                     # Project documentation and setup
├── churn_prediction/
│   ├── requirements.txt          # Python package list
│   ├── data/
│   │   └── processed_features.csv # Engineered and encoded features
│   ├── src/
│   │   ├── preprocessing.py      # Preprocessing & cleaning logic
│   │   ├── features.py           # Derived feature engineering calculations
│   │   ├── models.py             # Machine learning classifiers
│   │   ├── evaluate.py           # Validation, metric comparison & threshold tuning
│   │   └── explainability.py     # SHAP, PDP, and importance plots
│   ├── app/
│   │   └── streamlit_app.py      # Streamlit web dashboard application
│   ├── outputs/
│   │   ├── models/               # Saved scaler and classifier weights (.joblib)
│   │   └── plots/                # ROC comparisons and SHAP visuals
│   └── reports/
│       ├── research_paper.md     # In-depth technical & statistical paper
│       └── executive_summary.md  # Non-technical banking stakeholder brief
```

---

## 📈 Industry & Market Impact

In retail banking, this system delivers substantial financial and operational value:

### 1. Retention Campaign ROI Optimization
Historically, banks run untargeted loyalty offers (such as fee waivers or promotional rates) that result in high waste. Using this system at the optimized **0.30 decision threshold**, the bank knows that 60.24% of flagged customers are high-risk (Precision). This enables precise budgeting and reduces spend on false alarms, yielding higher return on retention investment.

### 2. Strategic Product Bundling
Our analysis disproves the common banking assumption that "more products = more loyal." We identified a U-shaped risk curve: customers with exactly **2 products** have a **7.58% churn rate**, while those with 3 or 4 products have **82.71% and 100.00% churn rates**, respectively. This insight allows product designers to cap aggressive cross-selling campaigns and focus on moving single-product clients (27.71% churn) to the 2-product sweet spot.

### 3. Explainability for Regulatory & Operational Trust
Regulators require bank-wide models to be transparent, and relationship managers will not trust "black-box" risk numbers. By using **SHAP waterfall plots**, front-line branch staff can view the exact factors pushing a client's risk score high (e.g. inactivity, single product holdings) and speak directly to those issues.

### 4. Interactive Strategic Planning
The **What-If Simulator** allows bank branch leadership to test simulated scenarios in real time. Before spending budget on loyalty initiatives, branch managers can verify if active account re-engagement is likely to drop a high-risk client back into a safe zone.

---

## 🛠️ Setup & Running

### Prerequisites
*   Python 3.9+
*   Homebrew (for macOS users to install `libomp` required by XGBoost)

### Installation
1.  **Clone the Repository**:
    ```bash
    git clone <repository_url>
    cd Unified-Mentor-Project-2
    ```

2.  **Set Up Virtual Environment**:
    ```bash
    python3 -m venv churn_prediction/venv
    source churn_prediction/venv/bin/activate
    ```

3.  **Install Requirements**:
    ```bash
    pip install -r churn_prediction/requirements.txt
    ```

### Execution
*   **Run Preprocessing Pipeline (Phase 1)**:
    ```bash
    python churn_prediction/src/preprocessing.py
    ```
*   **Run Training & Evaluation (Phase 2)**:
    ```bash
    python churn_prediction/src/evaluate.py
    ```
*   **Run Explainability & SHAP (Phase 3)**:
    ```bash
    python churn_prediction/src/explainability.py
    ```
*   **Launch Streamlit App (Phase 4)**:
    ```bash
    streamlit run churn_prediction/app/streamlit_app.py
    ```
