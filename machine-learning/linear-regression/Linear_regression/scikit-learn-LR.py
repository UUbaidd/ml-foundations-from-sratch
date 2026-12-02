from sklearn.linear_model import LinearRegression
import numpy as np
from sklearn.metrics import mean_squared_error
import time

def timed(func):
    def wrapper(*args,**kwargs):
        start_time = time.perf_counter()
        result = func(*args,**kwargs)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        print(f"{func.__name__} execution time is  {total_time} ")

X = np.array([[1,2,3,4],[2,3,5,6]])
#representing feature as row
print(f"Training data {X}")
X = X.T
#represening features as col
print(f"Training data {X}")

y = np.array([30,40,55,60]) 

model = LinearRegression()

model.fit(X,y) #learn realtionship between x and y , finding best values for w and b

print(f"W {model.coef_}")
print(f"b {model.intercept_}")
y_pred = model.predict(np.array(X))

mse = mean_squared_error(y,y_pred)
print(mse) #convergence



