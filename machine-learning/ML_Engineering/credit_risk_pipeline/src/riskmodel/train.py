# Read configuration and coordinate training

import argparse
import logging
from pathlib import Path

import joblib
import mlflow
import numpy as np
import yaml

from sklearn.model_selection import StratifiedKFold

from .data import load_data, split_data
from .preprocessing import build_preprocessor
from .model import build_model
from .evaluation import evaluate_cv, summerise_cv
from .metadata import save_metadata, build_metadata
from .tracking import (
    setup_tracking,
    log_parameters,
    log_metrics,
    log_model_artifact
)


# Load configuration file
def load_config(config_path):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    return config


# Train model
def train(config):
    configuration = load_config(config)

    setup_tracking()

    with mlflow.start_run():

        # Log training parameters
        log_parameters(configuration)

        # Load dataset
        logging.info("Loading dataset")

        dataset = load_data(configuration["data"]["path"])

        # Split dataset
        logging.info("Splitting data into train and test sets")

        train_x, test_x, train_y, test_y = split_data(dataset, configuration)

        logging.info("Training rows: %d", len(train_x))

        # Build preprocessing pipeline
        preprocessing = build_preprocessor(train_x, configuration)

        # Build model
        logging.info("Model configuration")

        model = build_model(preprocessing, configuration)

        # Configure artifact paths
        model_path = Path(configuration["artifacts"]["model_path"])

        metadata_path = Path(configuration["artifacts"]["metadata_path"])

        model_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        # Cross-validation
        cv = StratifiedKFold(**configuration["cross_validation"])

        logging.info("Evaluating model")

        cv_results = evaluate_cv( model, train_x, train_y, cv)
        summary = summerise_cv(cv_results)
        # Log evaluation metrics
        log_metrics(summary)
        # Train final model
        logging.info("Fitting model")
        model.fit(train_x, train_y)

        logging.info("Final model training completed successfully")

        # Save trained model
        joblib.dump(model, model_path)

        logging.info("Model saved successfully to %s", model_path)

        # Build and save metadata
        metadata = build_metadata(train_x, configuration)

        save_metadata(metadata, metadata_path)

        logging.info("Metadata saved successfully to %s", metadata_path)

        # Record Git commit hash
        mlflow.set_tag("git_commit", metadata["git_commit"])

        # Verify saved model
        recent_model = joblib.load(model_path)

        sample = train_x.iloc[:10]

        model_pred = model.predict_proba(sample)

        recent_pred = recent_model.predict_proba(sample)

        if not np.allclose(model_pred, recent_pred):
            raise ValueError("Reloaded model predictions do not match")

        logging.info("Model verification passed")

        # Log artifacts to MLflow
        log_model_artifact(str(model_path))

        mlflow.log_artifact(str(metadata_path))

    return model, summary


if __name__ == "__main__":

    # Create terminal argument parser
    parser = argparse.ArgumentParser()

    # Define configuration argument
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml"
    )

    # Read terminal arguments
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    model, summary = train(args.config)

    print(summary)