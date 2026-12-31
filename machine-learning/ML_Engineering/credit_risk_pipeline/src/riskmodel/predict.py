import joblib
import json

def load_model(model_path):
    model = joblib.load(model_path)
    return model

def predict(model, X, threshold=0.5):
    result = dict()
    probability = model.predict_proba(X)
    result["probability"] = probability[0][1]
    if result["probability"] >= threshold:
        
        result["label" ] = 1
    else:
        
        result["label" ] = 0


    return result

def load_metadata(metadata_path):
    with open(metadata_path, "r") as file:
        return json.load(file)

# meta_data = load_metadata("artifacts/metadata.json")

# result = predict(model, X, meta_data["threshold"])