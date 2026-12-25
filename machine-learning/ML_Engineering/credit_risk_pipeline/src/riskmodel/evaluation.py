#Data evalution logic
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
import pytest
import numpy as np
def summerise_cv(result):
    summary = {}

    for key, val in result.items():
        summary[key] = {"mean": np.mean(val), "std": np.std(val)}
    return summary
def evaluate_cv(model, x, y, cv):
    result = {"accuracy": [], "precision": [],"recall": [], "f1": []}
    for train_idx, val_idx in cv.split(x, y):
    
        x_fold_train = x.iloc[train_idx]
        x_fold_val = x.iloc[val_idx]
        y_fold_train = y.iloc[train_idx]
        y_fold_val = y.iloc[val_idx]
        model.fit(x_fold_train,y_fold_train)
        y_predict = model.predict(x_fold_val)
        accuracy = accuracy_score( y_fold_val, y_predict)
        recall = recall_score(y_fold_val, y_predict)
        f1_ = f1_score(y_fold_val, y_predict)
        precision = precision_score(y_fold_val, y_predict)
        result["accuracy"].append(accuracy)
        result["f1"].append(f1_)
        result["recall"].append(recall)
        result["precision"].append(precision)


    return result