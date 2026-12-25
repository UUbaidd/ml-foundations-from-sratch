# Credit Risk Prediction — ML Engineering Pipeline

## Project Overview

This project explores practical machine learning engineering concepts using the Home Credit Default Risk dataset to predict loan repayment difficulties.

The primary objective is to develop a reproducible, modular and maintainable ML training workflow.

## Key Concepts

- Modular programming and separation of concerns
- Configuration-driven training using YAML
- Scikit-learn preprocessing pipelines
- Stratified cross-validation and model comparison
- Data leakage prevention
- Automated testing and reproducibility
- Model persistence using Joblib
- CLI and Makefile automation

## Dataset

**Source:** [Home Credit Default Risk – Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk)

| Property | Value |
|---|---:|
| Observations | 307,511 |
| Input features | 120 |
| Numerical features | 104 |
| Categorical features | 16 |
| Class 0 | 91.93% |
| Class 1 | 8.07% |

## Exploratory Data Analysis

Initial EDA covered missing values, duplicates, class imbalance, descriptive statistics and selected feature anomalies.

Extensive EDA, outlier treatment and advanced feature engineering were intentionally limited because the primary learning objective was to understand professional ML engineering workflows and build a reproducible training pipeline. These areas remain important for future model improvements.

## Preprocessing and Evaluation

- Numerical features — Median imputation and standardisation.
- Categorical features — Most frequent imputation and one-hot encoding.
- Stratified 80/20 train-test split.
- Five-fold stratified cross-validation.
- Preprocessing fitted independently within each training fold.

## Model Comparison

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority Baseline | 91.93% | 0.00% | 0.00% | 0.00% |
| Logistic Regression | 91.91% | 46.92% | 1.19% | 2.33% |
| Balanced Logistic Regression | 68.82% | 16.01% | 67.44% | 25.88% |
| Balanced Logistic Regression (C=0.1) | 68.80% | 15.99% | 67.35% | 25.85% |

Balanced Logistic Regression was selected as Model V1 based on its recall, F1 score and consistency across validation folds.

All reported results are cross-validation averages.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn pyyaml joblib pytest
```

Place the dataset in `data/raw/application_train.csv`.

## Training and Testing

Training configuration is managed through `configs/base.yaml`.

```bash
make train
make test
```

The trained pipeline is saved in `artifacts/model_v1.joblib`.

Automated tests cover metric correctness, cross-validation structure, fold separation and deterministic training.

## Limitations

- Significant class imbalance and low precision.
- Limited feature engineering and outlier investigation.
- Uncalibrated prediction probabilities.
- Final held-out test evaluation pending.

This project serves as an educational ML engineering baseline. Further validation is required before real-world deployment.