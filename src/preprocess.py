
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def create_features(df):
    df = df.copy()

    # Standardize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
    )

    # The original UCI dataset may use "day".
    # The Streamlit app uses "day_of_week".
    if "day" in df.columns and "day_of_week" not in df.columns:
        df = df.rename(columns={"day": "day_of_week"})

    # Required column for feature engineering
    if "pdays" not in df.columns:
        raise ValueError("The 'pdays' column is missing.")

    # 1 = previously contacted, 0 = never contacted
    df["previously_contacted"] = (
        df["pdays"] != -1
    ).astype(int)

    # Remove duration to prevent target leakage
    df = df.drop(
        columns=["duration"],
        errors="ignore"
    )

    return df


def build_preprocessor(X):
    numerical_cols = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="unknown"
            )
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_pipeline,
                numerical_cols
            ),
            (
                "cat",
                categorical_pipeline,
                categorical_cols
            )
        ],
        remainder="drop"
    )

    return preprocessor
