from src.riskmodel.evaluate import calculate_metric, evaluate_baseline

import numpy as np
import pytest


y_true = [1, 0, 1, 0, 1]
y_pred = [1, 0, 0, 0, 1]
y_score = [0.90, 0.20, 0.40, 0.10, 0.80]
a = [1, 2, 3]
b = [1, 2, 3]


def test_calculate_metrics():
    result =  calculate_metric(y_true,y_pred,y_score)

    assert result["accuracy"] == pytest.approx(4/5)
    assert result["precision"] == pytest.approx(2/2)
    assert result["recall"] == pytest.approx(2/3)
    assert result["f1 score"] == pytest.approx(4/5)
    assert result["ROC_AUC"] == pytest.approx(1.0)
    assert np.array_equal(result["confusion_metrix"],[[2, 0], [1, 2]])

x_train = [[1], [2], [3], [4], [5]]
y_train = [0, 0, 0, 1, 1]

x_test = [[6], [7], [8], [9]]
y_test = [0, 0, 1, 1]

def test_majority_baseline():
    result = evaluate_baseline(x_train, y_train, x_test, y_test)
    assert result["accuracy"] == 0.5
    assert result["precision"] == 0
    assert result["recall"] == 0
    assert result["f1 score"] == 0
    assert result["ROC_AUC"] == 0.5
    assert np.array_equal(result["confusion_metrix"],[[2, 0],[2, 0]])

