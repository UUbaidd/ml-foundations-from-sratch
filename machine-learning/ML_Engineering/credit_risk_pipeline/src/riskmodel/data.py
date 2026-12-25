#data Splitting logic
from sklearn.model_selection import train_test_split

import pandas as pd

def load_data(data_path):
    data = pd.read_csv(data_path)
    return data

def split_data(data, config):

    ID_column = config["data"]["id_column"]
    Target = config["data"]["target"]
    train_data = data.drop(columns = [ID_column, Target])
    Y = data[Target]
    test_size = config["split"]["test_size"]
    random_state = config["split"]["random_state"]
    train_x, test_x, train_y, test_y = train_test_split(train_data, Y, test_size= test_size, random_state= random_state, stratify=Y)



    return  train_x, test_x, train_y, test_y 