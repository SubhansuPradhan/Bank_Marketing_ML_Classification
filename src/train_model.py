from scipy.optimize._basinhopping import RandomDisplacement
from fsspec.caching import ReadAheadCache
from src.clean_data import PROCESSED_DIR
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

from src.preprocess import (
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



