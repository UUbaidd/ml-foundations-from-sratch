#context manager lets Python automatically handle setup and cleanup, even if an error occurs.
#__enter__() — runs when entering the with block, typically performing setup.
#__exit__() — runs when leaving the with block, performing cleanup even when an exception
import time
from contextlib import contextmanager
import numpy as np

class Timer():
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self #return Timer() object, so that t.start_time is accessible


    def __exit__(self, exc_type, exc, tb):
        #self -> current Timer object
        #exc_type -> Type of exception like ValueError
        #exc -> exception object, including message
        #tb -> Trace back, where the error occurred
        self.end_time = time.perf_counter()
        self.total_time = self.end_time - self.start_time
        print(f"Elapsed Time {self.total_time}")


@contextmanager
def timed():
    S_time = time.perf_counter()

    try:
        yield
    finally:
        E_time = time.perf_counter()
        print(f"Total Execution time {E_time - S_time}")
with timed() as t:
    print("Starting Training")
    time.sleep(2)
    print("Ending Training")


@contextmanager
def seeded(seed):
    original_state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(original_state)
#Test case
# with seeded(42):
#     first = np.random.randint(1, 100)
# with seeded(42):
#     second = np.random.randint(1, 100)
# print(first, second)
# assert first == second

np.random.seed(10)
first = np.random.randint(1, 100)

with seeded(42):
    temporary = np.random.randint(1, 100)
    
second = np.random.randint(1, 100)
print(first, temporary, second)

#Some Other Testing Cases

#Two second wait
# with Timer() as t:
#     print("Training Started......")
#     time.sleep(2)
#     print("Training Ended")

#Exception 
# with Timer() as t:
#     print("Training Started......")
#     x = 10/0
#     print("Training Ended")



#Generator Based ContextManager
#Instead of using __enter__, __exit__ we can call yeild, this is generators based contextmanager