# Credit Risk Prediction

## Project Overview

This project aims to predict the likelihood of customers experiencing loan repayment difficulties using the Home Credit Default Risk dataset.

The primary focus is developing practical machine learning engineering skills through a reproducible, modular and maintainable training workflow.

The project covers preprocessing pipelines, cross-validation, model comparison, configuration-driven training, automated testing and model persistence.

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

Initial EDA included missing values, duplicate records, class distribution, descriptive statistics and selected feature anomalies.

Comprehensive outlier treatment, advanced feature engineering and detailed feature analysis were intentionally limited to prioritise building a reproducible ML engineering workflow.

## Preprocessing

- Numerical features: Median imputation and standardisation.
- Categorical features: Most frequent imputation and one-hot encoding.
- Stratified 80/20 train-test split.
- Five-fold stratified cross-validation.
- Preprocessing fitted within each training fold to prevent data leakage.

## Model Comparison

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority Baseline | 91.93% | 0.00% | 0.00% | 0.00% |
| Logistic Regression | 91.91% | 46.92% | 1.19% | 2.33% |
| Balanced Logistic Regression | 68.82% | 16.01% | 67.44% | 25.88% |
| Balanced Logistic Regression (C=0.1) | 68.80% | 15.99% | 67.35% | 25.85% |

Balanced Logistic Regression was selected as Model V1 because it achieved the highest mean recall and F1 score among the evaluated configurations.

### Selected Model Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 0.6882 | 0.0029 |
| Precision | 0.1601 | 0.0017 |
| Recall | 0.6744 | 0.0073 |
| F1 Score | 0.2588 | 0.0025 |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn pyyaml joblib pytest
```

Place the dataset in `data/raw/application_train.csv`.

## Training and Testing

Training parameters are managed through `configs/base.yaml`.

```bash
make train
make test
```

The trained preprocessing and classification pipeline is saved in:

```text
artifacts/model_v1.joblib
```

## Testing

Automated tests cover:

- Classification metric correctness
- Cross-validation output structure
- Training and validation fold separation
- Deterministic training

## Limitations

- Significant class imbalance.
- Low precision and high false-positive rate.
- Limited feature engineering and outlier investigation.
- Uncalibrated prediction probabilities.
- Final held-out test evaluation pending.

The current model is an educational baseline and requires further validation before real-world deployment.

## Technology Stack

Python, NumPy, Pandas, Scikit-learn, Pytest, YAML, Joblib and Make.