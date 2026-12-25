#Testing cases
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src.riskmodel.evaluation import evaluate_cv
import numpy as np
import pandas as pd


def test_classification_metrics():
    y_true = [1, 0, 1, 0, 1]
    y_pred = [1, 0, 0, 0, 1]

    assert accuracy_score(y_true, y_pred) == pytest.approx(4/5)
    assert f1_score(y_true, y_pred) == pytest.approx(4/5)
    assert precision_score(y_true, y_pred) == pytest.approx(2/2)
    assert recall_score(y_true, y_pred) == pytest.approx(2/3)



def test_evaluate_cv_structure():
    model = LogisticRegression()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    X, y = make_classification(
        n_samples=100,
        n_features=5,
        random_state=42
    )

    X = pd.DataFrame(X)
    y = pd.Series(y)

    result = evaluate_cv(model, X, y, cv)

    # Verify return type
    assert isinstance(result, dict)

    # Verify metric names
    assert set(result.keys()) == {"accuracy", "precision", "recall", "f1"}

    # Verify number of folds and valid metric ranges
    for scores in result.values():
        assert len(scores) == 5
        assert all(0 <= score <= 1 for score in scores)



def test_no_data_leakage():
     X, y = make_classification(
            n_samples=100,
            n_features=5,
            random_state=42
        )

     x = pd.DataFrame(X)
     y = pd.Series(y)
     cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
     for train_idx, val_idx in cv.split(X, y):
         assert set(train_idx).isdisjoint(val_idx)
         train = x.iloc[train_idx]
         scalar = StandardScaler()
         scaled = scalar.fit(train)
         assert np.allclose(train.mean(), scaled.mean_)

         
