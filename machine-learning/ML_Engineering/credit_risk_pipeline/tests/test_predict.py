import numpy as np
import pytest
from src.riskmodel.predict import predict
import joblib
from src.riskmodel.predict import load_model

class FakeModel:
    def predict_proba(self, X):
        return np.array([[0.20, 0.80]])

    
def test_prediction_output():
    model = FakeModel()
    result = predict(model, None, threshold=0.5)

    assert isinstance(result,dict)
    assert result["probability"] == 0.80
    assert result["label"] == 1


@pytest.mark.parametrize(
    "threshold, expected_label",
    [
        (0.50, 1),
        (0.90, 0),
        (0.80, 1)
    ]
)
def test_prediction_threshold(threshold, expected_label):
    model = FakeModel()
    result = predict(model, None, threshold=threshold)

    assert result["probability"] == pytest.approx(0.80)
    assert result["label"] == expected_label

def test_model_reload(tmp_path):

    model = FakeModel()
    model_path = tmp_path / "test_model.joblib"
    result = predict(model, None, threshold=0.5)
    joblib.dump(model, model_path)
    model_2 = load_model(model_path)
    result_2 = predict(model_2, None, threshold=0.5)

    assert result == result_2

    