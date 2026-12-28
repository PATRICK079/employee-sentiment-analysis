"""Input validation and deterministic text feature engineering."""

from pathlib import Path
import re
import pandas as pd

REQUIRED_COLUMNS = {"Subject", "body", "date", "from"}


def load_and_prepare(path: str | Path) -> pd.DataFrame:
    """Load the email CSV and add normalized text, dates, and basic features."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.copy()
    df["Subject"] = df["Subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    df["from"] = df["from"].fillna("unknown").astype(str).str.strip().str.lower()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).reset_index(drop=True)
    df["text"] = (df["Subject"] + " " + df["body"]).map(_clean_text)
    df["message_length"] = df["text"].str.len()
    df["word_count"] = df["text"].map(lambda value: len(value.split()))
    df["month"] = df["date"].dt.to_period("M").astype(str)
    return df


def _clean_text(value: str) -> str:
    value = value.replace("=20", " ").replace("=01", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()
