"""Monthly employee sentiment aggregation."""

import pandas as pd


def monthly_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate message scores by employee and calendar month."""
    grouped = df.groupby(["from", "month"], as_index=False).agg(
        monthly_score=("sentiment_score", "sum"),
        message_count=("sentiment_label", "size"),
        negative_count=("sentiment_label", lambda values: (values == "Negative").sum()),
        positive_count=("sentiment_label", lambda values: (values == "Positive").sum()),
        neutral_count=("sentiment_label", lambda values: (values == "Neutral").sum()),
        average_message_length=("message_length", "mean"),
        average_word_count=("word_count", "mean"),
    )
    return grouped.sort_values(["month", "monthly_score", "from"], ascending=[True, False, True])
