
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from src.preprocess import (
    create_features,
    build_preprocessor
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "bank_cleaned.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

# Standardize and engineer features
df = create_features(df)

# Clean target values
df["y"] = df["y"].astype(str).str.strip().str.lower()

# Keep only valid target labels
df = df[df["y"].isin(["yes", "no"])].copy()

# Separate features and target
X = df.drop(columns=["y"])

y = df["y"].map({
    "no": 0,
    "yes": 1
})

if y.isnull().any():
    raise ValueError("Invalid values found in target column.")

print("\nFeatures used for training:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())


# --------------------------------------------------
# 3. SPLIT DATA
# --------------------------------------------------

# First: 80% development data and 20% final test data
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second: split development data into 80% training
# and 20% validation.
# Final proportions: 64% train, 16% validation, 20% test.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.20,
    random_state=42,
    stratify=y_train_val
)

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))


# --------------------------------------------------
# 4. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    )
}


# --------------------------------------------------
# 5. TRAIN AND COMPARE USING VALIDATION DATA
# --------------------------------------------------

results = []

best_model_name = None
best_algorithm = None
best_f1 = -1

for name, algorithm in models.items():

    print(f"\nTraining {name}...")

    # Build a fresh preprocessor for each model
    preprocessor = build_preprocessor(X_train)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate on validation data, not test data
    predictions = pipeline.predict(X_val)
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        y_val,
        probabilities
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(auc, 4))

    # Select the best model using validation F1
    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_algorithm = algorithm


# --------------------------------------------------
# 6. SAVE MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\nValidation Model Comparison:")
print(results_df.to_string(index=False))

print("\nSelected model:", best_model_name)


# --------------------------------------------------
# 7. TRAIN FINAL MODEL
# --------------------------------------------------

# Combine training and validation data.
# The test set remains untouched until final evaluation.
final_preprocessor = build_preprocessor(X_train_val)

final_model = Pipeline([
    ("preprocessor", final_preprocessor),
    ("classifier", best_algorithm)
])

print("\nTraining final model...")

final_model.fit(X_train_val, y_train_val)


# --------------------------------------------------
# 8. FINAL TEST EVALUATION
# --------------------------------------------------

test_predictions = final_model.predict(X_test)

test_probabilities = (
    final_model.predict_proba(X_test)[:, 1]
)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

test_precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_auc = roc_auc_score(
    y_test,
    test_probabilities
)

print("\nFINAL TEST RESULTS")
print("-------------------------")
print("Accuracy :", round(test_accuracy, 4))
print("Precision:", round(test_precision, 4))
print("Recall   :", round(test_recall, 4))
print("F1 Score :", round(test_f1, 4))
print("ROC AUC  :", round(test_auc, 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["No", "Yes"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))


# --------------------------------------------------
# 9. SAVE FINAL MODEL
# --------------------------------------------------

MODEL_PATH = MODEL_DIR / "best_model.pkl"

joblib.dump(
    final_model,
    MODEL_PATH
)

print("\nModel saved at:", MODEL_PATH)


# --------------------------------------------------
# 10. SAVE METADATA
# --------------------------------------------------

metadata = {
    "best_model": best_model_name,
    "selection_metric": "Validation F1 Score",
    "validation_f1_score": float(best_f1),
    "test_accuracy": float(test_accuracy),
    "test_precision": float(test_precision),
    "test_recall": float(test_recall),
    "test_f1_score": float(test_f1),
    "test_roc_auc": float(test_auc),
    "features": X.columns.tolist()
}

with open(MODEL_DIR / "metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# 11. SAVE FINAL TEST RESULTS
# --------------------------------------------------

test_results = X_test.copy()

test_results["actual"] = y_test
test_results["predicted"] = test_predictions
test_results["subscription_probability"] = test_probabilities

test_results.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

print("\nTraining completed successfully!")
