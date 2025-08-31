import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from src.config import OUTPUT_DIR

OUT_DIR = os.path.join(OUTPUT_DIR, "models")
os.makedirs(OUT_DIR, exist_ok=True)
PREPROCESSOR_PATH = os.path.join(OUT_DIR, "preprocessor.joblib")


def build_preprocessor(num_features, cat_features):
    num_transformer = StandardScaler()
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)  
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_features),
            ("cat", cat_transformer, cat_features)
        ]
    )
    return preprocessor


def fit_and_save_preprocessor(df: pd.DataFrame, feature_cols: list, target_col: str = "target_num"):
    df = df.copy()
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col} not found in dataframe")

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    num_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_features = [c for c in feature_cols if c not in num_features]

    print("Numeric features:", num_features)
    print("Categorical features:", cat_features)

    pre = build_preprocessor(num_features, cat_features)
    pre.fit(X_train)

    joblib.dump({
        "preprocessor": pre,
        "num_features": num_features,
        "cat_features": cat_features
    }, PREPROCESSOR_PATH)

    print("Saved preprocessor to:", PREPROCESSOR_PATH)
    return PREPROCESSOR_PATH


if __name__ == "__main__":
    processed_path = os.path.join(OUTPUT_DIR, "processed", "processed_master_featured.csv")
    if not os.path.exists(processed_path):
        raise FileNotFoundError(processed_path + " not found. Run preprocessing + feature engineering first.")
    df = pd.read_csv(processed_path)

    exclude = ["customerid", "loan_default", "loan_default_str", "target_num"]
    feature_candidates = [c for c in df.columns if c not in exclude]

    feature_cols = [c for c in feature_candidates if c in (
        ["loan_amount", "loan_amount_k", "age", "loan_per_age", "age_bin",
         "recent_loan", "employment_status_clients", "education_level",
         "bank_account_type", "is_closed", "missing_count"]
    )]

    if not feature_cols:
        feature_cols = feature_candidates[:8]
    fit_and_save_preprocessor(df, feature_cols)
