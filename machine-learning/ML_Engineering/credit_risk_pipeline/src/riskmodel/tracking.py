import os
import mlflow


def setup_tracking():
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5001"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Credit-Risk-Prediction")


def log_parameters(config):
    for key, value in config["split"].items():
        mlflow.log_param(f"split_{key}", value)

    for key, value in config["model"].items():
        mlflow.log_param(f"model_{key}", value)

    for key, value in config["cross_validation"].items():
        mlflow.log_param(f"cross_validation_{key}", value)


def log_metrics(summary):
    for key, value in summary.items():
        mlflow.log_metric(f"{key}_mean", value["mean"])
        mlflow.log_metric(f"{key}_std", value["std"])


def log_model_artifact(model_path):
    mlflow.log_artifact(model_path)


def log_evaluation_metrics(model_metrics, baseline_metrics):

    for key, value in model_metrics.items():
        if key != "confusion_metrix":
            metric_name = key.lower().replace(" ", "_")
            mlflow.log_metric(f"test_{metric_name}", float(value))

    for key, value in baseline_metrics.items():
        if key != "confusion_metrix":
            metric_name = key.lower().replace(" ", "_")
            mlflow.log_metric(f"baseline_{metric_name}", float(value))