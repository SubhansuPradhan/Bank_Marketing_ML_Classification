import joblib
import pandas as pd 

from pathlib import Path 

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/best_model.pkl"

model = joblib.load(MODEL_PATH)

def predict_subscription(customer_data):

    input_df = pd.DataFrame([customer_data])

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    results = "Yes" if prediction == 1 else "No"

    return results, probability

    