import pandas as pd 
import joblib 
import json 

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
    roc_auc_score
)

from preprocess import (
    create_features,
    build_preprocessor
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/bank_cleaned.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
PROCESSED_DIR = ROOT / "data/processed"

df = pd.read_csv(DATA_PATH)

df = create_features(df)

x = df.drop(columns = ["y"])
y = df["y"].map({"no": 0, "yes": 1})

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size = 0.20,
    random_state=42, 
    stratify=y 
)

test_data = x_test.copy()
test_data["y"] = y_test 

test_data.to_csv(
    PROCESSED_DIR / "test_data.csv",
    index = False
) 

preprocessor = build_preprocessor(x_train)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter = 2000, 
        class_weight="balanced"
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
        n_jobs= -1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    )
}

results = []
best_model = None
best_score = -1
best_name = None

for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    print(f"\nTraining {name}....")

    pipeline.fit(x_train, y_train)

    prediction = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]

    accuracy = accuracy_score(y_test, prediction)

    precision = precision_score(
        y_test, prediction, zero_division=0
    )

    recall = recall_score(
        y_test, prediction, zero_division=0
    )

    f1 = f1_score(
        y_test, prediction, zero_division=0
    )

    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    print("Accuracy", round(accuracy, 4))
    print("Precision", round(precision, 4))
    print("Recall", round(recall, 4))
    print("F1 Score", round(f1, 4))
    print("ROC AUC", round(auc, 4))
    
    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_name = name

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\nModel Comparison: ")
print(results_df)


joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl"
)

metadata = {
    "best_model": type(best_model).__name__,
    "selection_metric": "F1 SCORE",
    "selection_score": float(best_score),
    "features": x.columns.tolist()
}

with open(MODEL_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\nBest Model: ", best_model)
print("Saved Successfully !")












