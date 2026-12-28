"""Linear regression over monthly employee sentiment scores."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


FEATURES = [
    "message_count", "negative_count", "positive_count", "neutral_count",
    "average_message_length", "average_word_count", "month_index",
]


def fit_regression(monthly: pd.DataFrame, random_state: int = 42) -> tuple[LinearRegression, pd.DataFrame, dict]:
    """Fit and evaluate a transparent baseline regression on monthly records."""
    data = monthly.copy().sort_values(["month", "from"])
    data["month_index"] = pd.factorize(data["month"], sort=True)[0]
    data = data.dropna(subset=FEATURES + ["monthly_score"])
    if len(data) < 4:
        raise ValueError("At least four monthly employee records are required for regression.")
    X, y = data[FEATURES], data["monthly_score"]
    test_size = max(1, int(round(len(data) * 0.2)))
    if test_size >= len(data):
        test_size = 1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = LinearRegression().fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)) if len(y_test) > 1 else float("nan"),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    evaluation = X_test.copy()
    evaluation["actual"] = y_test.to_numpy()
    evaluation["predicted"] = predictions
    return model, evaluation, metrics
