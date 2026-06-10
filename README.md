# Healthcare Risk Prediction Using Machine Learning

Predicting arterial thromboembolism (ATE) risk from structured EHR data using machine learning models including Random Forest and XGBoost.

## Key Results

- Processed healthcare records from **25,000+ patients**
- Achieved **AUC ≈ 0.86**
- Improved model recall by **7–12%**
- Applied patient-level train/test split to prevent data leakage
- Evaluated multiple tree-based machine learning models

---

## Project Background

This project originated as a graduate-level machine learning project and was later extended under faculty supervision for further research exploration.

Due to patient privacy restrictions, the public GitHub version uses synthetic data while preserving the original machine learning workflow and system design.

---

## Problem Statement

Arterial thromboembolism (ATE) is a serious cardiovascular complication associated with significant morbidity and mortality. Early identification of high-risk patients can support clinical decision-making and improve preventative care strategies.

The objective of this project is to develop a machine learning pipeline capable of identifying patients with elevated ATE risk using structured healthcare data.

---

## System Architecture

```mermaid
flowchart LR

A[EHR Records] --> B[Data Cleaning]

B --> C[ICD Code Selection]

C --> D[Feature Engineering]

D --> E[Patient-Level Train/Test Split]

E --> F[Class Balancing]

F --> G[Random Forest]

F --> H[XGBoost]

G --> I[Model Evaluation]

H --> I

I --> J[AUC / Precision / Recall]
```

---

## Dataset

The original research dataset contained:

- 25,000+ patient records
- Demographic information
- Diagnosis history
- ICD-based clinical codes
- Outcome labels indicating ATE occurrence

For privacy reasons, the repository includes a synthetic dataset that mimics the structure of the original data.

---

## Methodology

### Data Preprocessing

- Applied inclusion and exclusion criteria based on ICD code definitions
- Removed duplicate diagnosis events
- Converted diagnosis history into binary indicator features
- Performed data cleaning and cohort balancing

### Feature Engineering

- Demographic variables
- Diagnosis-code-derived features
- Binary encoding of clinically relevant conditions

### Model Training

Models evaluated:

- Random Forest
- XGBoost

Training strategy:

- Patient-level train/test split
- 5-fold cross-validation
- Hyperparameter tuning

### Class Imbalance Handling

To address class imbalance, random undersampling was applied to the majority class prior to model training.

---

## Results

| Metric | Value |
|----------|----------|
| AUC | ~0.86 |
| Recall Improvement | 7–12% |
| Cross Validation | 5-Fold |

The final models demonstrated stable predictive performance across demographic subgroups while maintaining strong recall for high-risk patients.

---

## Technology Stack

### Programming

- Python

### Machine Learning

- Scikit-learn
- XGBoost
- Random Forest

### Data Processing

- Pandas
- NumPy

### Visualization

- Matplotlib

---

## Repository Structure

```text
.
├── data/
├── notebooks/
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
├── requirements.txt
└── README.md
```

---

## Future Improvements

Potential future directions include:

- Temporal sequence modeling
- Deep learning approaches
- Explainable AI techniques
- Clinical deployment pipelines
- Real-time risk monitoring systems

---

## Disclaimer

This repository is intended for educational and portfolio purposes. The original healthcare dataset is not publicly available due to privacy and compliance requirements.