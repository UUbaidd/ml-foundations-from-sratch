#deterministic test
from src.riskmodel.train import train
from sklearn.datasets import make_classification
import pandas as pd
import numpy as np

from pathlib import Path


def test_training_is_deterministic(tmp_path, monkeypatch):

    # Get the original configuration file's absolute path
    config_path = Path("configs/base.yaml").resolve()

    # Temporarily change the working directory
    monkeypatch.chdir(tmp_path)

    # Use a temporary MLflow database
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI",
        "sqlite:///mlflow.db"
    )

    # Generate synthetic data
    df = create_test_data()

    # Create temporary dataset directory
    data_path = Path("data/raw/application_train.csv")
    data_path.parent.mkdir(parents=True, exist_ok=True)

    # Save synthetic dataset
    df.to_csv(data_path, index=False)

    # Train twice using identical configuration
    _, summary_1 = train(config_path)
    _, summary_2 = train(config_path)

    # Verify reproducibility
    assert summary_1 == summary_2

def create_test_data():

    X, y = make_classification(n_samples=200, n_features=5,random_state=42,)
    df = pd.DataFrame(X)
    df["TARGET"] = y
    df["SK_ID_CURR"] = np.arange(1, len(df)+1)
    df["NAME_CONTRACT_TYPE"] = np.where(df["SK_ID_CURR"] % 2 == 0, "cash loans", "revolving loans")
    return df

data = create_test_data()

print(data.head())
print(data.shape)
print(data["TARGET"].value_counts())
print(data["NAME_CONTRACT_TYPE"].value_counts())


