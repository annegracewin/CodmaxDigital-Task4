from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "housing.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "location", "parking"]
TARGET = "price"

def train():
    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES], df[TARGET]

    numeric = ["area_sqft", "bedrooms", "bathrooms", "age_years"]
    categorical = ["location", "parking"]

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, predictions)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions)))
    }

    bundle = {"model": pipeline, "features": FEATURES, "metrics": metrics}
    joblib.dump(bundle, MODEL_DIR / "house_price_model.joblib")
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("Model training completed.")
    print(f"R²: {metrics['r2']:.3f}")
    print(f"MAE: ₹{metrics['mae']:,.0f}")
    print(f"RMSE: ₹{metrics['rmse']:,.0f}")
    print(f"Saved model to: {MODEL_DIR / 'house_price_model.joblib'}")

if __name__ == "__main__":
    train()
