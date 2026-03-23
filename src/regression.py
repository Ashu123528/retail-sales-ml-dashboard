import os
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# ──────────────────────────────────────────────
# TRAIN MAIN MODEL (Linear Regression)
# ──────────────────────────────────────────────

def train_model(df):
    X = df[["Age", "Quantity", "Price per Unit"]]
    y = df["Total Amount"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    score = r2_score(y_test, preds)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/sales_model.pkl")

    return model, score


# ──────────────────────────────────────────────
# LOAD SAVED MODEL
# ──────────────────────────────────────────────

def load_model():
    return joblib.load("models/sales_model.pkl")


# ──────────────────────────────────────────────
# COMPARE MODELS — returns {name: r2_score}
# ──────────────────────────────────────────────

def compare_models(df):
    X = df[["Age", "Quantity", "Price per Unit"]]
    y = df["Total Amount"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = round(r2_score(y_test, preds), 4)

    return results


# ──────────────────────────────────────────────
# FULL METRICS — used by app.py to save TXT
# returns {name: {R2, MAE, RMSE}}
# ──────────────────────────────────────────────

def full_metrics(df):
    X = df[["Age", "Quantity", "Price per Unit"]]
    y = df["Total Amount"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42),
    }

    out = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        out[name] = {
            "R2":   round(r2_score(y_test, preds), 4),
            "MAE":  round(mean_absolute_error(y_test, preds), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 2),
        }
    return out
