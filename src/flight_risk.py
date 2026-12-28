"""Assignment-defined rolling 30-day negative-message flight-risk flags."""

import pandas as pd


def identify_flight_risk(df: pd.DataFrame, threshold: int = 4, window_days: int = 30) -> pd.DataFrame:
    """Flag employees with at least threshold negative messages in any rolling window."""
    negatives = df[df["sentiment_label"].eq("Negative")].copy()
    records = []
    for employee, group in negatives.groupby("from"):
        dates = group["date"].sort_values().reset_index(drop=True)
        left = 0
        for right, end in enumerate(dates):
            while (end - dates.iloc[left]).days >= window_days:
                left += 1
            count = right - left + 1
            if count >= threshold:
                records.append({
                    "from": employee,
                    "window_start": dates.iloc[left].date().isoformat(),
                    "window_end": end.date().isoformat(),
                    "negative_message_count": count,
                    "flight_risk": True,
                })
                break
    return pd.DataFrame(records, columns=["from", "window_start", "window_end", "negative_message_count", "flight_risk"])
