"""Deterministic monthly employee rankings."""

import pandas as pd


def monthly_rankings(monthly: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Return top/bottom n employees per month with alphabetical tie breaks."""
    frames = []
    for month, group in monthly.groupby("month"):
        positive = group[group["monthly_score"] > 0].sort_values(
            ["monthly_score", "from"], ascending=[False, True]
        ).head(n).assign(ranking_type="Top positive")
        negative = group[group["monthly_score"] < 0].sort_values(
            ["monthly_score", "from"], ascending=[True, True]
        ).head(n).assign(ranking_type="Top negative")
        frames.append(pd.concat([positive, negative], ignore_index=True))
    if not frames:
        return pd.DataFrame(columns=[*monthly.columns, "ranking_type"])
    return pd.concat(frames, ignore_index=True).sort_values(["month", "ranking_type", "monthly_score"])
