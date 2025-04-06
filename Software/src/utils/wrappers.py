"""Wrappers for logging and timing functions."""

import time
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar, cast

from src.utils.logging_config import get_component_logger

# Define generic type variables for the decorator
P = ParamSpec("P")
R = TypeVar("R")


def timing_decorator(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator to log the execution time of a function.

    Args:
        func: The function to be decorated.
    """

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> tuple[R, float]:
        """Wrapper function to log the execution time of a function."""
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        duration = end - start
        return result, duration

    return cast("Callable[P, R]", wrapper)


def log_tool_usage(func: Callable[P, R]) -> Callable[P, R]:
    """Log the usage of a tool function.

    Args:
        func: The function to be decorated.
    """

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        """Wrapper function to log tool usage and handle exceptions."""
        logger = get_component_logger(component="agent", name="tools", tqdm_compatible=False)
        tool_name = getattr(func, "__name__", "unknown")

        logger.info("Tool called: %s", tool_name)

        try:
            result = func(*args, **kwargs)
            logger.info("Tool %s completed successfully", tool_name)

        except Exception:
            logger.exception("Tool %s failed", tool_name)
            raise
        else:
            return result

    return cast("Callable[P, R]", wrapper)
