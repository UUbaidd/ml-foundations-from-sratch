#read configuration and coordinate training

import yaml
from .data import load_data, split_data
from .preprocessing import build_preprocessor
from .model import build_model
from .evaluation import evaluate_cv, summerise_cv
from sklearn.model_selection import StratifiedKFold
import logging
import joblib   
from pathlib import Path
import argparse
import numpy as np

#Loading config/base.yaml file
def load_config(config_path):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    return config

#training model
def train(config):
    configuration = load_config(config)
    logging.info("Loading dataset")
    dataset = load_data(configuration["data"]["path"])
    logging.info("Spliting data into train, test sets")
    train_x, test_x, train_y, test_y  = split_data(dataset, configuration)
    logging.info("Training rows: %d", len(train_x))
    preprocessing = build_preprocessor(train_x, configuration)
    logging.info("Model configuration")
    model = build_model(preprocessing,configuration)
    model_path = Path(configuration["artifacts"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(**configuration["cross_validation"])
    logging.info("Evaluating Model")
    cv_results = evaluate_cv(model, train_x,train_y, cv)
    summary = summerise_cv(cv_results)
    logging.info("Fitting Model")
    model.fit(train_x, train_y)
    logging.info("Final model training completed successfully")
    joblib.dump(model, model_path)
    logging.info("Model saved successfully to %s", model_path)
    recent_model = joblib.load(model_path)
    sample = train_x.iloc[:10]
    model_pred = model.predict_proba(sample)
    recent_pred = recent_model.predict_proba(sample)
    print(np.allclose(model_pred, recent_pred))

    return model, summary


if __name__ == "__main__":
    #Creates an object to handle terminal arguments
    parser = argparse.ArgumentParser() 

    #add_argument: Defines which argument Python should accept
    #--config: Name of the terminal argument
    #default: Uses this path if no argument is supplied
    parser.add_argument("--config", type=str, default="configs/base.yaml")

    #Reads and stores the supplied arguments
    args = parser.parse_args() 
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    model, summary = train(args.config)
    
    print(summary)