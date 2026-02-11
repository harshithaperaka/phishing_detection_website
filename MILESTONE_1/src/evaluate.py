import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------
# 1. Load Dataset
# -----------------------------
DATA_PATH = "../data/web_page_phishing.csv"
MODEL_PATH = "../models/xgboost_phishing_model.pkl"

df = pd.read_csv(DATA_PATH)

# Drop non-numeric column
df.drop("url", axis=1, inplace=True)

# -----------------------------
# 2. Handle Missing Values
# -----------------------------
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].nunique() <= 2:
            df[col].fillna(df[col].mode()[0], inplace=True)

df.fillna(df.median(numeric_only=True), inplace=True)

# -----------------------------
# 3. Split Features & Label
# -----------------------------
X = df.drop("status", axis=1)
y = df["status"].map({"legitimate": 0, "phishing": 1})

# Same split as training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 4. Load Trained Model
# -----------------------------
model = joblib.load(MODEL_PATH)
print("Model loaded successfully")

# -----------------------------
# 5. Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 6. Evaluation Metrics
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")

# -----------------------------
# 7. Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# -----------------------------
# 8. Detailed Classification Report
# -----------------------------
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))
