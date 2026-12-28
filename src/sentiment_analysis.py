"""Transparent, offline sentiment labeling for unlabeled email text."""

import re
from collections.abc import Iterable
import pandas as pd

# A compact, auditable lexicon. It is intentionally offline: no email content
# leaves the machine and reruns produce identical labels.
POSITIVE_WORDS = {
    "agree", "appreciate", "awesome", "benefit", "best", "better", "brilliant",
    "congratulations", "excellent", "excited", "glad", "good", "great", "happy",
    "helpful", "hope", "improve", "improved", "love", "nice", "pleased", "progress",
    "successful", "success", "thanks", "thank", "welcome", "win", "wonderful",
}
NEGATIVE_WORDS = {
    "angry", "annoyed", "awful", "bad", "blame", "broken", "complaint", "concern",
    "concerned", "delay", "disappointed", "difficult", "failure", "hate", "issue",
    "late", "loss", "lost", "mistake", "negative", "problem", "ridiculous", "risk",
    "sorry", "terrible", "unacceptable", "wrong", "worry", "worried", "worse",
}
NEGATIONS = {"no", "not", "never", "without", "isn't", "don't", "didn't", "cannot"}
INTENSIFIERS = {"very": 1.5, "extremely": 2.0, "really": 1.25, "highly": 1.5}


def score_text(text: str) -> tuple[str, float]:
    """Return label and bounded score in [-1, 1] using a negation-aware lexicon."""
    tokens = re.findall(r"[a-z']+", str(text).lower())
    if not tokens:
        return "Neutral", 0.0
    total = 0.0
    for index, token in enumerate(tokens):
        value = 1 if token in POSITIVE_WORDS else -1 if token in NEGATIVE_WORDS else 0
        if value == 0:
            continue
        if any(previous in NEGATIONS for previous in tokens[max(0, index - 3):index]):
            value *= -1
        if index and tokens[index - 1] in INTENSIFIERS:
            value *= INTENSIFIERS[tokens[index - 1]]
        total += value
    score = max(-1.0, min(1.0, total / max(1.0, len(tokens) ** 0.5)))
    if score >= 0.12:
        label = "Positive"
    elif score <= -0.12:
        label = "Negative"
    else:
        label = "Neutral"
    return label, round(score, 6)


def label_messages(df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
    """Add reproducible sentiment labels and scores to a prepared dataframe."""
    if text_column not in df.columns:
        raise KeyError(f"Missing text column: {text_column}")
    result = df.copy()
    labels_scores = result[text_column].map(score_text)
    result["sentiment_label"] = labels_scores.map(lambda item: item[0])
    result["sentiment_score"] = labels_scores.map(lambda item: item[1])
    return result
