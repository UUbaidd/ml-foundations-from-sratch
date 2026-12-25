
#model pipeline
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression



def build_model(preprocessor, config):
    model_pipeline = Pipeline(steps=[("preprocessing_pipeline", preprocessor),("model",LogisticRegression(max_iter=config["model"]["max_iter"],class_weight=config["model"]["class_weight"],C=config["model"]["C"]))])
    return model_pipeline