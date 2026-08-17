# Credit Risk Analytics

An end-to-end credit risk analytics project that evaluates borrower default risk using Python, machine learning, PostgreSQL, SQL, and Power BI.

The project uses a large consumer credit dataset with over 300,000 loan applicants to identify key default-risk drivers, develop classification models, segment customers by risk level, and build an interactive credit risk dashboard.

---

## Project Objectives

- Analyze borrower characteristics associated with default risk
- Build and compare credit default classification models
- Identify important credit risk drivers
- Segment customers into Low, Medium, and High Risk groups
- Store processed credit risk data in PostgreSQL
- Develop SQL-based risk reporting queries
- Build an interactive Power BI dashboard for portfolio monitoring

---

## Dataset

The analysis uses the Home Credit Default Risk application dataset.

Dataset size:

- 307,511 borrowers
- 122 raw variables
- 8.07% observed default rate

The raw dataset was reduced to a focused set of borrower, loan, demographic, external credit-score, and engineered financial variables for modeling and reporting.

Raw and processed CSV files are excluded from this repository due to file size.

---

## Technology Stack

- **Python** — data processing, exploratory analysis, feature engineering, machine learning, risk segmentation
- **Pandas / NumPy** — data manipulation and analytical calculations
- **Scikit-learn** — Logistic Regression and Random Forest modeling
- **Matplotlib** — model and EDA visualization
- **PostgreSQL** — storage of processed and scored credit-risk data
- **SQL** — portfolio risk reporting and customer-level analysis
- **Power BI** — interactive risk dashboard and visualization
- **Git / GitHub** — version control and project documentation

---

## Analytics Workflow

```text
Raw Loan Application Data
        ↓
Data Inspection
        ↓
Data Cleaning & Feature Engineering
        ↓
Exploratory Credit Risk Analysis
        ↓
Logistic Regression Baseline
        ↓
Random Forest Model
        ↓
Model Evaluation & Feature Importance
        ↓
Customer Risk Segmentation
        ↓
PostgreSQL Database
        ↓
SQL Risk Reporting
        ↓
Power BI Dashboard
```
---

## Power BI Dashboard

An interactive two-page Power BI dashboard was developed to monitor portfolio credit risk and analyze key default-risk drivers.

### Page 1 — Portfolio Risk Overview

The overview page provides:

- 307,511 total customers
- 8.07% portfolio default rate
- 599.03K average credit amount
- 47,901 High Risk customers
- Customer distribution by credit risk segment
- Actual default rate by risk segment
- Average model score by risk segment
- Default rate by age group
- Interactive Risk Segment filtering

![Credit Risk Overview](dashboard/credit_risk_overview.png)

### Page 2 — Risk Driver Analysis

The risk-driver page analyzes default rates across:

- Education level
- Credit-to-income ratio
- Income type
- External credit score
- Interactive Risk Segment filtering

![Risk Driver Analysis](dashboard/risk_driver_analysis.png)

---

## Key Findings

The analysis identified several clear patterns associated with credit default risk:

- Customers classified as **High Risk** had an actual default rate of **26.86%**, compared with **6.55%** for Medium Risk and **0.62%** for Low Risk customers.
- Default risk decreased substantially with age, from **11.44%** among customers under 30 to **4.92%** among customers aged 60 and above.
- Education level showed a strong relationship with default risk. Customers with lower secondary education had a **10.93%** default rate, compared with **1.83%** for customers with an academic degree.
- External credit scores were strong indicators of default risk. Customers in the lowest external credit-score group had an **18.84%** default rate, while customers in the highest group had a **1.76%** default rate.
- Credit-to-income ratio showed a non-linear relationship with default risk, with the highest observed default rate occurring in the middle credit-to-income range.
- The risk segmentation framework successfully separated customers into groups with substantially different observed default rates.

---

## Model Performance

## Model Performance

Two classification models were developed and evaluated:

- **Logistic Regression:** ROC-AUC = **0.7441**
- **Random Forest:** ROC-AUC = **0.7519**

The Random Forest model achieved slightly stronger discriminatory performance than the Logistic Regression baseline.

Feature importance analysis identified the external credit-score variables (`EXT_SOURCE_3`, `EXT_SOURCE_2`, and `EXT_SOURCE_1`) as the strongest predictors of default risk. Other important factors included credit term, borrower age, employment history, credit amount, and credit-to-income ratio.

The predicted probabilities from the Random Forest model were used to segment customers into **Low, Medium, and High Risk** groups for portfolio monitoring and reporting.

![Model ROC Curve](images/model_roc_curve.png)

![Feature Importance](images/feature_importance.png)

---

## Repository Structure

```text
Credit-Risk-Analytics/
│
├── dashboard/
│   ├── Credit_Risk_Analytics.pbix
│   ├── credit_risk_overview.png
│   └── risk_driver_analysis.png
│
├── images/
│   ├── default_rate_by_age.png
│   ├── default_rate_by_education.png
│   ├── ext_source_2_default.png
│   ├── feature_importance.png
│   └── model_roc_curve.png
│
├── sql/
│   └── credit_risk_queries.sql
│
├── src/
│   ├── data_inspection.py
│   ├── data_processing.py
│   ├── eda_analysis.py
│   ├── credit_model.py
│   ├── random_forest_model.py
│   ├── model_analysis.py
│   ├── risk_segmentation.py
│   └── database_loader.py
│
├── .gitignore
├── README.md
└── requirements.txt