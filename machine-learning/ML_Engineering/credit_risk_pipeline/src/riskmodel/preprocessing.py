
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def build_preprocessor(X_train, config):
    numerical_features = X_train.select_dtypes(include = "number").columns
    categorical_features = X_train.select_dtypes(exclude = "number").columns
    numerical_pipeline = Pipeline(steps=[("imputer",SimpleImputer(strategy=config["preprocessing"]["Numerical_Imputer"]["strategy"])),("standardisation",StandardScaler())])
    categorical_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy=config["preprocessing"]["categorical_Imputer"]["strategy"])),("encoding", OneHotEncoder(handle_unknown=config["preprocessing"]["OneHotEncoding"]["handle_unknown"]) )])
    preprocessing_pipeline = ColumnTransformer(transformers= [("Numerical",numerical_pipeline,numerical_features),("categorical",categorical_pipeline,categorical_features)])
    
    return preprocessing_pipeline