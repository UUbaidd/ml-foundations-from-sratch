from .train import load_config
from .data import load_data, split_data
from sklearn.metrics import accuracy_score, f1_score,confusion_matrix, precision_score, recall_score, roc_auc_score, log_loss
from .predict import load_model, load_metadata
from sklearn.dummy import DummyClassifier
import pandas as pd
from .stats import bootstrap_ci
import json
from pathlib import Path
import mlflow
import numpy as np
from .tracking import setup_tracking, log_evaluation_metrics



def evaluate(config_path):
    
    configuration = load_config(config_path)
    data_ = load_data(configuration["data"]["path"])
    x_train, x_test, y_train, y_test = split_data(data_, configuration)
    model = load_model(configuration["artifacts"]["model_path"])
    meta_data = load_metadata(configuration["artifacts"]["metadata_path"])
    result = model.predict_proba(x_test)
    y_score= result[:,1]
    y_pred = (y_score >= configuration["metadata"]["threshold"]).astype(int)
    metrices = calculate_metric(y_test, y_pred, y_score)
    base_line = evaluate_baseline(x_train, y_train, x_test, y_test)
    save_predictions(y_test, y_pred, y_score, configuration["artifacts"]["predictions_path"])
    return y_pred, y_score, metrices, base_line 


def calculate_metric(y_test, y_pred, y_score):
    result = dict()

    result["accuracy"] = accuracy_score(y_test, y_pred)
    result["f1 score"] = f1_score(y_test, y_pred)
    result["precision"] = precision_score(y_test, y_pred, zero_division= 0)
    result["recall"] = recall_score(y_test, y_pred)
    result["ROC_AUC"] = roc_auc_score(y_test, y_score)
    result["log_loss"] = log_loss(y_test, y_score)
    result["confusion_metrix"] = confusion_matrix(y_test, y_pred)
    return result


def evaluate_baseline(x_train, y_train, x_test, y_test):
    DC = DummyClassifier(strategy="most_frequent")
    DC.fit(x_train,y_train)
    pred =  DC.predict(x_test)
    prediction = DC.predict_proba(x_test)
    score = prediction[:,1]
    metric = calculate_metric(y_test, pred, score)
    return metric

def save_predictions(y_true, y_pred, y_score, output_path):
    result = pd.DataFrame({"y_true": y_true, "y_pred":y_pred,"y_score":y_score})
    result.to_csv(output_path, index=False)


def financial_cost(confusion_mat, FP_cost, FN_cost):
    final = dict()
    FP = confusion_mat[0][1]
    FN = confusion_mat[1][0]
    FP_cst = FP_cost * FP
    FN_cst = FN * FN_cost
    total = FP_cst + FN_cst
    final["FN"] = FN_cst
    final["FP"] = FP_cst
    final["total"] = total
    return final





def log_saved_evaluation(config_path):

    configuration = load_config(config_path)

    predictions_path = configuration["artifacts"]["predictions_path"]
    evaluation_path = configuration["artifacts"]["evaluation_path"]

    predictions = pd.read_csv(predictions_path)

    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    y_score = predictions["y_score"]
    accuracy_low , accuracy_high = bootstrap_ci(accuracy_score, y_true, y_pred)
    roc_auc_score_low , roc_auc_score_high = bootstrap_ci(roc_auc_score, y_true, y_score)
    
    print(accuracy_low, accuracy_high)
    print(roc_auc_score_low,roc_auc_score_high)
    # Calculate Model V1 metrics
    model_metrics = calculate_metric(y_true, y_pred, y_score)

    # Reconstruct majority baseline
    baseline_pred = np.zeros(len(y_true), dtype=int)
    baseline_score = np.zeros(len(y_true), dtype=float)

    baseline_metrics = calculate_metric(
        y_true, baseline_pred, baseline_score
    )

    # Save evaluation results locally
    save_evaluation_results(
        model_metrics,
        baseline_metrics,
        evaluation_path
    )

    # Log results to MLflow
    setup_tracking()

    with mlflow.start_run(run_name="Model-V1-Final-Evaluation"):
        log_evaluation_metrics(model_metrics, baseline_metrics)
        mlflow.log_artifact(evaluation_path)
        mlflow.log_metric("roc_auc_score_low ", roc_auc_score_low)
        mlflow.log_metric("roc_auc_score_high", roc_auc_score_high)
        mlflow.log_metric("accuracy_low", accuracy_low)
        mlflow.log_metric("accuracy_high", accuracy_high)

    print("Evaluation results saved and logged successfully.")






def save_evaluation_results(model_metrics, baseline_metrics, output_path):

    results = {
        "model_v1": model_metrics.copy(),
        "baseline": baseline_metrics.copy()
    }

    for metrics in results.values():
        metrics["confusion_metrix"] = metrics["confusion_metrix"].tolist()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    
model_matrix = [[39086, 17452],
                [1591, 3374]]

baseline_matrix = [[56538, 0],
                   [4965, 0]]


if __name__ == "__main__":
    log_saved_evaluation("configs/base.yaml")


# if __name__ == "__main__":
#     _, _, metrics, baseline = evaluate("configs/base.yaml")


#     print("Model V1:", metrics)
#     print("Baseline:", baseline)
#     financial_cost(model_matrix, 50, 1000)
#     financial_cost(baseline_matrix, 50, 1000)
