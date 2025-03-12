import logging
import time
from functools import wraps
from typing import TypeVar, ParamSpec, cast
from collections.abc import Callable

# Define generic type variables for the decorator
P = ParamSpec("P")
R = TypeVar("R")


def timing_decorator(func: Callable[P, R]) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        duration = end - start
        logging.debug("Function '%s' executed in %.4f seconds.", func.__name__, duration)
        return result

    return cast(Callable[P, R], wrapper)
