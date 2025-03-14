import logging
import time
from functools import wraps
import traceback
from typing import TypeVar, ParamSpec, cast
from collections.abc import Callable

from src.utils.logging_config import get_component_logger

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


def log_tool_usage(func: Callable[P, R]) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        logger = get_component_logger(component="agent", name="tools")
        tool_name = getattr(func, "__name__", "unknown")

        args_repr = [repr(a)[:50] + ("..." if len(repr(a)) > 50 else "") for a in args]
        kwargs_repr = [f"{k}={v!r}"[:50] + ("..." if len(f"{k}={v!r}") > 50 else "") for k, v in kwargs.items()]
        signature = ", ".join(args_repr + kwargs_repr)

        logger.info(
            "Tool called: %s",
            tool_name,
            extra={
                "tool_name": tool_name,
                "args_count": len(args),
                "kwargs_count": len(kwargs),
                "signature": signature[:200] + ("..." if len(signature) > 200 else ""),
            },
        )

        try:
            result = func(*args, **kwargs)
            result_str = str(result)
            result_preview = result_str[:100] + ("..." if len(result_str) > 100 else "")

            logger.info(
                "Tool %s completed successfully",
                tool_name,
                extra={
                    "tool_name": tool_name,
                    "result_type": type(result).__name__,
                    "result_length": len(result_str),
                    "result_preview": result_preview,
                },
            )
            return result

        except Exception as e:
            logger.error(
                "Tool %s failed",
                tool_name,
                extra={
                    "tool_name": tool_name,
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
            raise

    return cast(Callable[P, R], wrapper)
