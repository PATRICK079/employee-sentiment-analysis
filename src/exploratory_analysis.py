"""EDA tables and visualizations."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def create_outputs(df: pd.DataFrame, monthly: pd.DataFrame, rankings: pd.DataFrame,
                   risk: pd.DataFrame, evaluation: pd.DataFrame, output_dir: str | Path) -> dict:
    """Write EDA tables and PNG charts; return key output paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = output_dir.parent / "reports"
    predictions_dir = output_dir.parent / "predictions"
    reports_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    df.describe(include="all",).transpose().to_csv(reports_dir / "dataset_summary.csv")
    df.isna().sum().rename("missing_count").to_csv(reports_dir / "missing_values.csv")
    monthly.to_csv(reports_dir / "monthly_employee_scores.csv", index=False)
    rankings.to_csv(reports_dir / "employee_rankings.csv", index=False)
    risk.to_csv(reports_dir / "flight_risk.csv", index=False)
    evaluation.to_csv(predictions_dir / "regression_evaluation.csv", index=False)

    paths = {}
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="sentiment_label", order=["Positive", "Neutral", "Negative"])
    plt.title("Message Sentiment Distribution"); plt.xlabel("Sentiment"); plt.ylabel("Messages")
    paths["sentiment_distribution"] = output_dir / "sentiment_distribution.png"; plt.tight_layout(); plt.savefig(paths["sentiment_distribution"], dpi=160); plt.close()

    trend = df.groupby("month", as_index=False).agg(average_sentiment=("sentiment_score", "mean"))
    plt.figure(figsize=(10, 5)); sns.lineplot(data=trend, x="month", y="average_sentiment", marker="o")
    plt.xticks(rotation=45, ha="right"); plt.title("Average Monthly Sentiment Trend"); plt.ylabel("Average sentiment score")
    paths["monthly_trend"] = output_dir / "monthly_sentiment_trend.png"; plt.tight_layout(); plt.savefig(paths["monthly_trend"], dpi=160); plt.close()

    top = monthly.groupby("from", as_index=False)["monthly_score"].sum().sort_values("monthly_score").tail(15)
    plt.figure(figsize=(9, 7)); sns.barplot(data=top, x="monthly_score", y="from", color="#4c78a8")
    plt.title("Employees by Cumulative Monthly Sentiment Score"); plt.xlabel("Cumulative score")
    paths["employee_scores"] = output_dir / "employee_score_ranking.png"; plt.tight_layout(); plt.savefig(paths["employee_scores"], dpi=160); plt.close()

    plt.figure(figsize=(7, 5)); sns.scatterplot(data=evaluation, x="actual", y="predicted")
    limits = [evaluation[["actual", "predicted"]].min().min(), evaluation[["actual", "predicted"]].max().max()]
    plt.plot(limits, limits, "--", color="black"); plt.title("Actual vs Predicted Monthly Sentiment")
    paths["regression"] = output_dir / "regression_actual_vs_predicted.png"; plt.tight_layout(); plt.savefig(paths["regression"], dpi=160); plt.close()
    return {key: str(value) for key, value in paths.items()}
