import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import yaml
import os

# Load params
with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)

# Load cleaned data
df = pd.read_csv(params["data"]["cleaned_path"])

# Fix TotalCharges
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# Drop customerID
df.drop(columns=["customerID"], inplace=True)

# Binary encoding
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_cols:
    df[col] = df[col].map({"Yes": 1, "No": 0})

df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# One-hot encoding
cat_cols = ["MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"]
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Scale numeric features
scaler = StandardScaler()
scale_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
df[scale_cols] = scaler.fit_transform(df[scale_cols])

# Train-test split
X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=params["data"]["test_size"],
    random_state=params["data"]["random_state"]
)

# Save
os.makedirs("data/processed", exist_ok=True)
train_df = X_train.copy()
train_df["Churn"] = y_train.values
test_df = X_test.copy()
test_df["Churn"] = y_test.values

train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("✅ Preprocessing done! train.csv and test.csv saved.")