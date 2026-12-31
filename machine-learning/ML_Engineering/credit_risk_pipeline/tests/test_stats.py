from src.riskmodel.stats import bootstrap_ci
from sklearn.metrics import accuracy_score
import numpy as np


y_true = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
y_pred = [1, 0, 0, 0, 1, 0, 1, 1, 1, 0]

def test_bootstrap_reproducibility():
    result= bootstrap_ci(accuracy_score, y_true, y_pred)
    result_2 = bootstrap_ci(accuracy_score, y_true, y_pred)

    assert result == result_2


def test_bootstrap_mean_matches_normal_ci():
    rng = np.random.default_rng(42)
    data = rng.normal(loc=100, scale=15, size=1000)
    data_mean = np.mean(data)
    data_std = np.std(data, ddof=1)
    SE = data_std/np.sqrt(len(data))
    low = data_mean - 1.96 * SE
    high = data_mean + 1.96 * SE
    low_1, high_1 = bootstrap_ci(mean_metric,data, data)
    assert np.allclose(low, low_1,atol=0.15, rtol=0)
    assert np.allclose(high, high_1,atol=0.15, rtol=0)

    

def mean_metric(y_true, y_score):
    return np.mean(y_true)