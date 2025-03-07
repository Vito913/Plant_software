import logging
import time
from functools import wraps


def timing_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        duration = end - start
        logging.debug(
            "Function '%s' executed in %.4f seconds.", func.__name__, duration
        )
        return result

    return wrapper
