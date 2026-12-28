import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from employee_ranking import monthly_rankings
from flight_risk import identify_flight_risk
from sentiment_analysis import score_text


def test_sentiment_handles_empty_and_negation():
    assert score_text("")[0] == "Neutral"
    assert score_text("not good")[0] == "Negative"


def test_rolling_flight_risk_uses_strict_30_day_window():
    df = pd.DataFrame({
        "from": ["a"] * 4,
        "date": pd.to_datetime(["2020-01-01", "2020-01-10", "2020-01-20", "2020-01-30"]),
        "sentiment_label": ["Negative"] * 4,
    })
    result = identify_flight_risk(df)
    assert result.iloc[0]["negative_message_count"] == 4


def test_ranking_tie_breaks_alphabetically():
    monthly = pd.DataFrame({
        "from": ["z@example.com", "a@example.com"],
        "month": ["2020-01", "2020-01"],
        "monthly_score": [2, 2],
    })
    result = monthly_rankings(monthly, n=2)
    assert result.iloc[0]["from"] == "a@example.com"
