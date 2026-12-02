import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. CREATE DIRECTORIES
# ============================================================

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)


# ============================================================
# 2. LOAD RAW DATA
# ============================================================

DATA_PATH = "data/heart_cleveland_upload.csv"

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("\nRaw dataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# ============================================================
# 3. DATA CLEANING
# ============================================================

print("\n" + "=" * 50)
print("DATA CLEANING")
print("=" * 50)

# Replace common missing-value symbols
df = df.replace(
    ["?", "NA", "N/A", ""],
    np.nan
)

# Remove duplicate rows
duplicates = df.duplicated().sum()

print(f"Duplicate rows found: {duplicates}")

df = df.drop_duplicates()

print(f"Dataset shape after removing duplicates: {df.shape}")


# Convert columns to numeric
for column in df.columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# Show missing values
print("\nMissing values:")
print(df.isnull().sum())


# ============================================================
# 4. DEFINE FEATURES AND TARGET
# ============================================================

features = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

target = "condition"


# Check columns
missing_columns = [
    column
    for column in features + [target]
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )


# ============================================================
# 5. FEATURES AND TARGET
# ============================================================

X = df[features]

y = df[target]


# Remove rows where target is missing
valid_rows = y.notna()

X = X.loc[valid_rows]

y = y.loc[valid_rows]


# ============================================================
# 6. TARGET CONVERSION
# ============================================================

# Your dataset already uses:
#
# 0 = No Heart Disease
# 1 = Heart Disease

y = y.astype(int)

print("\nTarget distribution:")
print(y.value_counts())

print("\nTarget meaning:")
print("0 = No Heart Disease")
print("1 = Heart Disease")


# ============================================================
# 7. SAVE CLEANED DATA
# ============================================================

cleaned_df = X.copy()

cleaned_df["condition"] = y

cleaned_df.to_csv(
    "data/cleaned_heart_data.csv",
    index=False
)

print("\nCleaned dataset saved:")
print("data/cleaned_heart_data.csv")


# ============================================================
# 8. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n" + "=" * 50)
print("TRAIN / TEST SPLIT")
print("=" * 50)

print("Training records:", len(X_train))
print("Testing records :", len(X_test))


# ============================================================
# 9. ML PIPELINE
# ============================================================

model = Pipeline([

    # Handle missing values
    (
        "imputer",
        SimpleImputer(
            strategy="median"
        )
    ),

    # Feature scaling
    (
        "scaler",
        StandardScaler()
    ),

    # Classification
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])


# ============================================================
# 10. TRAIN MODEL
# ============================================================

print("\n" + "=" * 50)
print("MODEL TRAINING")
print("=" * 50)

model.fit(
    X_train,
    y_train
)

print("Model training completed.")


# ============================================================
# 11. PREDICTION
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# 12. MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n" + "=" * 50)
print("CONFUSION MATRIX")
print("=" * 50)

print(cm)


# ============================================================
# 14. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 50)
print("CLASSIFICATION REPORT")
print("=" * 50)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Heart Disease",
            "Heart Disease"
        ],
        zero_division=0
    )
)


# ============================================================
# 15. SAVE MODEL
# ============================================================

MODEL_PATH = "models/heart_disease_model.joblib"

joblib.dump(
    model,
    MODEL_PATH
)

print("\n" + "=" * 50)
print("MODEL SAVED")
print("=" * 50)

print(f"Model saved to: {MODEL_PATH}")