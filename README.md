# Adverse Drug Reaction (ADR) Prediction

Predicts whether a reported drug–patient case results in an adverse reaction, using patient
demographics, drug information and case seriousness indicators.

## Approach

1. **Exploratory analysis** — distribution of adverse reactions, and how they vary by drug,
   gender, death outcome and hospitalisation.
2. **Feature selection** — a Random Forest classifier is trained on the one-hot encoded
   features, and the top 10 features are selected by Gini importance.
3. **Prediction** — a Gaussian Naive Bayes classifier performs the binary classification.
4. **Evaluation** — precision/recall/F1 report, confusion matrix and ROC-AUC curve.

## Tech stack

Python, pandas, scikit-learn, seaborn, matplotlib.

## Data

The CSV files are **not included in this repository** (they contain case-level adverse event
records). To run the code, place these two files in the project root:

| File | Contents |
| --- | --- |
| `extracted_data.csv` | Raw extracted case records |
| `subset_preprocessed_data.csv` | Cleaned subset with an `Adverse_Reaction` target column and the drug/patient feature columns |

## Notes

This is an academic project (final year, 2024).
