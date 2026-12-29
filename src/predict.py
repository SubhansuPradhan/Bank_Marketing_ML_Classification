
# src/predict.py
import joblib
import pandas as pd

from pathlib import Path

from src.preprocess import create_features


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}. "
        "Run python -m src.train_model first."
    )

model = joblib.load(MODEL_PATH)


def predict_subscription(customer_data):

    # Convert Streamlit input into a DataFrame
    input_df = pd.DataFrame([customer_data])

    # Apply exactly the same feature engineering as training
    input_df = create_features(input_df)

    # Get the columns used when fitting the preprocessor
    expected_columns = (
        model.named_steps["preprocessor"]
        .feature_names_in_
        .tolist()
    )

    received_columns = input_df.columns.tolist()

    # Find missing columns
    missing_columns = sorted(
        set(expected_columns) - set(received_columns)
    )

    if missing_columns:
        raise ValueError(
            "Required input columns are missing: "
            + ", ".join(missing_columns)
            + ". Check the customer input dictionary in app.py."
        )

    # Keep only the expected columns and their training order
    input_df = input_df.reindex(
        columns=expected_columns
    )

    # Predict class
    prediction = model.predict(input_df)[0]

    # Get probability for class 1 (Yes)
    class_labels = list(model.classes_)
    yes_index = class_labels.index(1)

    probability = model.predict_proba(
        input_df
    )[0][yes_index]

    result = "Yes" if prediction == 1 else "No"

    return result, float(probability)
