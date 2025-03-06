import time
from functools import wraps
import logging


def timing_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        duration = end - start
        logging.debug(f"Function '{func.__name__}' executed in {duration:.4f} seconds.")
        return result

    return wrapper
