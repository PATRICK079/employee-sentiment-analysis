# Employee Sentiment Analysis

This project analyzes the supplied unlabeled employee-message CSV. It labels messages as Positive, Negative, or Neutral, calculates monthly employee sentiment scores, ranks employees, identifies assignment-defined flight-risk windows, and evaluates a linear regression baseline for monthly sentiment scores.

## Important privacy and scope note

The workflow is fully local and makes no API calls. It does not email, upload, or message anyone. The dataset contains email addresses and message content; generated files should be kept private. No Word document is created, following the assignment note. The report is provided as Markdown and CSV/PNG outputs.

The dataset has no ground-truth sentiment or actual employee-departure labels. Flight risk therefore means the assignment-defined behavioral flag only: at least four negative messages within a rolling 30-day window. It is not proof or a probability that an employee will leave.

## Project structure

```text
employee-sentiment-analysis/
├── data/raw/                 # local input CSV (ignored by git)
├── data/processed/           # labeled messages
├── notebooks/                # reproducible analysis notebook
├── outputs/
│   ├── visualizations/       # PNG charts
│   ├── reports/              # CSV and JSON summaries
│   └── predictions/          # regression evaluation
├── notebooks/                # complete analysis workflow
├── requirements.txt
└── README.md
```

## Setup and execution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/employee_sentiment_analysis.ipynb
```

Run the notebook cells from top to bottom. It loads `data/raw/test.csv`, cleans the messages, labels sentiment, creates EDA charts, calculates monthly scores and rankings, identifies rolling 30-day flight-risk indicators, evaluates the regression model, and writes outputs under `outputs/`.

To execute the notebook non-interactively:

```bash
jupyter nbconvert --to notebook --execute notebooks/employee_sentiment_analysis.ipynb \
  --output employee_sentiment_analysis_executed.ipynb --output-dir notebooks
```

## Methodology

### Sentiment labeling

The messages are unlabeled, so the project uses TextBlob polarity scores. TextBlob returns a polarity value in `[-1, 1]`; scores at or above `0.05` are Positive, scores at or below `-0.05` are Negative, and the remainder are Neutral. Empty messages are Neutral with a score of zero. This approach is reproducible and keeps message contents local, but it is not a substitute for a human-labeled validation set or a domain-trained language model.

### Monthly score and ranking

Each Positive, Neutral, and Negative message contributes `+1`, `0`, and `-1`, respectively. Scores are grouped by the sender email and calendar month. Monthly rankings use descending score and alphabetical sender tie-breaking. The output contains the top three positive and top three negative employees for every month where the score is non-zero.

### Flight risk

Negative messages are sorted by employee and date. A sender is flagged when any inclusive rolling interval containing the messages spans fewer than 30 elapsed days and contains at least four negative messages. This directly implements the assignment's rolling-window rule.

### Regression

The baseline linear regression uses monthly message count, positive/negative/neutral counts, average message length, average word count, and a chronological month index. It reports MAE, RMSE, and R² on a held-out random test split. Because the target score is derived from positive and negative counts, the model can be close to a mathematical reconstruction rather than a causal forecast. Results should therefore be interpreted as a transparent feature-to-score baseline, not evidence that the features cause sentiment or that future attrition can be predicted.

## Actual run findings

The supplied file produced 2,191 usable messages from 10 senders across 24 calendar months. Using TextBlob polarity, the sentiment labels were 1,250 Positive, 675 Neutral, and 266 Negative. The aggregate top three anonymized employee identifiers by summed monthly score had scores of 122, 117, and 108. The rolling 30-day rule flagged nine anonymized employees. These are model-derived screening outputs, not verified employee attitudes or attrition outcomes.

The regression test split produced MAE approximately `0.000`, RMSE approximately `0.000`, and R² `1.000` across 48 held-out monthly employee rows. Because positive and negative counts are direct ingredients of the target score, this performance is mechanically determined and must not be interpreted as predictive evidence.

## Outputs

After execution, inspect the CSV files in `outputs/reports/` and `outputs/predictions/` for dataset counts, flight-risk flags, rankings, and regression evaluation. Charts are stored in `outputs/visualizations/`. Findings in this README are based on the supplied dataset and the TextBlob workflow.

## Limitations

- Sentiment labels are weak labels because the source data has no gold-standard annotations.
- Email sender addresses are used as employee identifiers because no separate employee ID is supplied.
- No actual attrition outcome is available, so flight risk is a rule-based screening flag.
- Email dates and content context may not represent employment chronology.
- The regression target is mechanically related to several input features and should not be treated as a causal or deployment-ready predictive model.
