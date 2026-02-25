# ====================================
# Train Credit Fraud Detection Model
# ====================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ------------------------------
# Load Dataset
# ------------------------------
data = pd.read_csv("credit_card_fraud_10k.csv")

print("Dataset Loaded Successfully!")
print("Columns:", data.columns)

# ------------------------------
# Separate Features and Target
# ------------------------------
# Usually fraud column is named 'Class'
X = data.drop("Class", axis=1)   # features
y = data["Class"]                # target (0 = Safe, 1 = Fraud)

# ------------------------------
# Train-Test Split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# Feature Scaling
# ------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------------
# Train Model
# ------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ------------------------------
# Evaluate Model
# ------------------------------
y_pred = model.predict(X_test)

print("\nModel Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ------------------------------
# Save Model & Scaler
# ------------------------------
joblib.dump(model, "cc_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and Scaler saved successfully!")