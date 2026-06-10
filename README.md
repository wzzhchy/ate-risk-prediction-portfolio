# ATE Risk Prediction with Synthetic EHR Data

This repository is a portfolio-friendly reconstruction of an academic machine learning project on arterial thromboembolism (ATE) risk prediction from electronic health records (EHRs). It keeps the modeling story clear and interview-safe while removing any private clinical data.

## Problem Statement

Arterial thromboembolism is a serious cardiovascular event that can lead to stroke, myocardial infarction, or limb ischemia. The original project explored whether structured EHR signals, especially diagnosis histories, could help predict elevated ATE risk earlier.

This public version focuses on a simple, explainable binary classification pipeline:

- represent diagnosis history as binary features
- split data at the patient level
- address class imbalance with random undersampling
- compare Random Forest and XGBoost
- evaluate with AUC, precision, and recall

## Data Privacy Note

The original project used restricted EHR data and cannot be shared publicly.

To make the project safe for GitHub, this repository includes a small synthetic dataset with the same high-level schema:

- `patient_id`
- `age`
- `gender`
- `diagnosis_codes`
- `label`

The synthetic data is fully generated and does not correspond to real patients.

## What Was Kept from the Original Work

This repo is intentionally simpler than the private research version, but it preserves the main modeling idea found in the original notebook and paper notes:

- diagnosis-code-based feature construction
- tree-based models for risk prediction
- attention to class imbalance
- interest in subgroup analysis and model interpretability

In the original notebook, the workflow used ICD-based multi-hot encoding plus Random Forest and XGBoost models, with additional gender and ethnicity subgroup experiments. In the paper draft, the broader research framing emphasized EHR-based risk prediction, feature filtering, and model comparison.

## Repository Structure

```text
ate-risk-prediction-portfolio/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── synthetic_ehr.csv
├── notebooks/
│   └── demo.ipynb
├── results/
└── src/
    ├── preprocessing.py
    ├── feature_engineering.py
    ├── train.py
    └── evaluate.py
```

## Methodology

1. Generate or load a synthetic patient-level dataset.
2. Parse semicolon-delimited diagnosis codes.
3. Binary encode a selected set of diagnosis codes.
4. Perform a patient-level train/test split.
5. Apply random undersampling to the training set only.
6. Train:
   - Random Forest
   - XGBoost
7. Evaluate on the untouched test set using:
   - ROC AUC
   - Precision
   - Recall

## How to Run

Create a virtual environment, install dependencies, and run the pipeline from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.preprocessing
python -m src.train
python -m src.evaluate
```

After training, the repository writes:

- `results/metrics.csv`
- `results/metrics.json`
- `results/predictions.csv`

## Results

Use this table as a placeholder until you run the code locally:

| Model | AUC | Precision | Recall |
|---|---:|---:|---:|
| Random Forest | 0.84 | 0.61 | 0.58 |
| XGBoost | 0.87 | 0.66 | 0.62 |

These values are example placeholders for presentation only. Replace them with the metrics produced in `results/metrics.csv` after running the pipeline.

## Interview Talking Points

- Why synthetic data was necessary: privacy and reproducibility
- Why binary diagnosis features were a reasonable first baseline
- Why undersampling was applied only to the training set
- Why comparing Random Forest and XGBoost is useful in tabular healthcare ML
- What you would add next in a production or research setting:
  - calibration analysis
  - subgroup fairness checks
  - temporal validation
  - richer clinical features such as medications, labs, and utilization history
