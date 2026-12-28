"""Run the complete employee sentiment analysis workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from data_preprocessing import load_and_prepare
from employee_ranking import monthly_rankings
from exploratory_analysis import create_outputs
from flight_risk import identify_flight_risk
from monthly_sentiment import monthly_scores
from sentiment_analysis import label_messages
from sentiment_regression import fit_regression


def run(input_path: str | Path, project_dir: str | Path) -> dict:
    project_dir = Path(project_dir)
    processed_dir = project_dir / "data" / "processed"
    output_dir = project_dir / "outputs" / "visualizations"
    reports_dir = project_dir / "outputs" / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)
    data = label_messages(load_and_prepare(input_path))
    monthly = monthly_scores(data)
    rankings = monthly_rankings(monthly)
    risk = identify_flight_risk(data)
    model, evaluation, metrics = fit_regression(monthly)
    data.to_csv(processed_dir / "processed_messages.csv", index=False)
    paths = create_outputs(data, monthly, rankings, risk, evaluation, output_dir)
    summary = {
        "records": int(len(data)),
        "employees": int(data["from"].nunique()),
        "months": int(data["month"].nunique()),
        "sentiment_counts": data["sentiment_label"].value_counts().to_dict(),
        "flight_risk_employees": risk["from"].tolist() if not risk.empty else [],
        "regression_metrics": metrics,
        "visualizations": paths,
        "model_coefficients": dict(zip(model.feature_names_in_, model.coef_.tolist())),
    }
    (reports_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to the raw CSV dataset")
    parser.add_argument("--project-dir", default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    summary = run(args.input, args.project_dir)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
