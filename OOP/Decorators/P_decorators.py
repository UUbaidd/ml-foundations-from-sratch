#A higher-order function is a function that accepts another function as an argument or returns a function.
#A decorator typically contains an inner function called a wrapper
def greet():
    print("Hello")

def decorator(func):
    def wrapper():
        print("Wrapper Start Here")
        func()
        print("Wrapper Ends Here")
        
    return wrapper

decorated_greet = decorator(greet)

import time
from functools import wraps

def timed(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        
        start_time = time.perf_counter()
        result = func(*args,**kwargs)
        end_time = time.perf_counter()
        Elapsed_time = end_time - start_time
        print(f"{func.__name__} execution time is {Elapsed_time:.4f} ")
        return result
    return wrapper


def log_call(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f"Calling {func.__name__}")
        result = func(*args,**kwargs)
        return result
    return wrapper

@timed # calculate = timed(calculate)
@log_call
def calculate(a,b):
    return a+b




print(calculate(4,7)) #we call calculate(4, 7) but Wrapper receives args = (4, 7)
print(calculate.__name__)