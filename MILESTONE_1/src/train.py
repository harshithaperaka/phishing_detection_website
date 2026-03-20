import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import joblib
DATA_PATH = "../data/web_page_phishing.csv"

df = pd.read_csv(DATA_PATH)
print("Dataset loaded successfully")
print("Shape:", df.shape)
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].nunique() <= 2:
            df[col].fillna(df[col].mode()[0], inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)
print("Missing values handled")
df.drop("url", axis=1, inplace=True)
X = df.drop("status", axis=1)
y = df["status"]
y = y.map({"legitimate": 0, "phishing": 1})
print(y.value_counts())
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train-test split completed")


model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)
print("Model training completed")


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")

os.makedirs("../models", exist_ok=True)
joblib.dump(model, "../models/xgboost_phishing_model.pkl")

print("Model saved successfully in models/ folder")
