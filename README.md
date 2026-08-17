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