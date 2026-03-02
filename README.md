# Customer Churn Prediction – MLOps Project

## Assignment Scope

This repository currently covers the **Data Engineering** portion of the Customer Churn Prediction MLOps assignment.

The focus at this stage is to:

- Clean and validate the raw churn dataset
- Encode categorical features
- Scale numeric features
- Produce a modeling-ready dataset

Downstream modeling, orchestration, tracking, and deployment components are TBD.

# Dataset Files

- `Churn Prediction DataSet.csv` – Raw dataset (7043 rows, 21 columns)
- `dataset-raw.xlsx` – Sheet1: raw data, Sheet2: cleaned/encoded data
- `dataset-cleaned.csv` – Final processed dataset (7043 rows, 30 columns)

Target Variable:
`Churn (Yes / No)`

# Preprocessing Summary

## 1. Removed Identifier Column

- Dropped `customerID` (non-predictive unique identifier).

## 2. Data Type Fixes

- Converted `TotalCharges` to numeric.
- Replaced blank `TotalCharges` with `0` (typically when `tenure = 0`).
- Verified numeric consistency for:
  - `tenure`
  - `MonthlyCharges`
  - `TotalCharges`

## 3. Missing Value Validation

- Checked all columns for null values.
- Confirmed no unresolved missing values remain in the cleaned dataset.
- Verified logical consistency (e.g., no negative tenure).

## 4. Binary Encoding (0/1)

Encoded the following features:

- `gender` (Male = 1, Female = 0)
- `Partner`
- `Dependents`
- `PhoneService`
- `PaperlessBilling`
- `Churn`

Service-related features encoded as:

- Yes = 1
- No / No service = 0

Applied to:
`MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`,
`TechSupport`, `StreamingTV`, `StreamingMovies`.

## 5. One-Hot Encoding

Applied to multi-category features:

### InternetService

- `Internet_DSL`
- `Internet_Fiber`
- `Internet_No`

### Contract

- `Contract_month`
- `Contract_1year`
- `Contract_2year`

### PaymentMethod

- `PM_electronic_check`
- `PM_mailed_check`
- `PM_bank_transfer`
- `PM_credit_card`

Note:
One dummy column per category group may be removed during modeling to prevent multicollinearity in linear models.

## 6. Feature Scaling

Min-max scaling applied to:

- `tenure`
- `MonthlyCharges`
- `TotalCharges`

Scaled features stored as:

- `tenure_scaled`
- `MonthlyCharges_scaled`
- `TotalCharges_scaled`

Original values retained.

# Cleaned Dataset Schema

`dataset-cleaned.csv` (30 columns):

`gender`, `SeniorCitizen`, `Partner`, `Dependents`,  
`tenure`, `tenure_scaled`,  
`PhoneService`, `MultipleLines`,  
`Internet_DSL`, `Internet_Fiber`, `Internet_No`,  
`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`,  
`Contract_month`, `Contract_1year`, `Contract_2year`,  
`PaperlessBilling`,  
`PM_electronic_check`, `PM_mailed_check`, `PM_bank_transfer`, `PM_credit_card`,  
`MonthlyCharges`, `MonthlyCharges_scaled`,  
`TotalCharges`, `TotalCharges_scaled`,  
`Churn`

# Current Status

The dataset is:

- Cleaned and validated
- Fully numeric
- Encoded and scaled
- Free of null values
- Ready for model development

# Upcoming Work (TBD)

## Model Development (Part 2)

- Train Logistic Regression
- Train Random Forest
- Train XGBoost / Gradient Boosting
- Perform hyperparameter tuning
- Evaluate using:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - ROC-AUC
  - Confusion Matrix

## MLflow Integration (TBD)

- Log parameters
- Log metrics
- Log artifacts
- Track experiments
- Register best model

## DVC Pipeline (TBD)

Pipeline stages to be created:

- data_ingestion
- preprocessing
- training
- evaluation

Push remote storage to DAGsHub.

## Airflow Orchestration (TBD)

Airflow DAG will automate:

- Data ingestion
- Data validation
- Feature engineering
- Model training
- Model evaluation
- Model registration

## REST API Deployment (TBD)

- Deploy best model using FastAPI
- Implement POST /predict endpoint
- Return churn probability and prediction
- Dockerize application

## DAGsHub Integration (TBD)

- Git tracking
- DVC remote
- MLflow experiment linkage
- Artifact management

## Bonus: LLM-Based Retention Incentives (Optional – TBD)

- Integrate pre-trained LLM
- Generate personalized retention messages
- Demonstrate prompt engineering control

# Conclusion

The data engineering stage has been completed and validated.  
The dataset is fully prepared for modeling and downstream MLOps integration.

Subsequent work will focus on model development, experiment tracking, orchestration, and deployment to deliver a fully production-grade churn prediction system.
