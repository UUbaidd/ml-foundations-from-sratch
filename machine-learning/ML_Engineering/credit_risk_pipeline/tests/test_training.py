#deterministic test
from src.riskmodel.train import train

def test_training_is_deterministic():
    config_path = "configs/base.yaml"
    _, summary_1 = train(config_path)
    _, summary_2 = train(config_path)
    assert summary_1 == summary_2