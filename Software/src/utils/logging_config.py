"""Centralized logging configuration for the plant monitoring system."""

import logging
import logging.handlers

from tqdm import tqdm


class TqdmLoggingHandler(logging.Handler):
    """Custom logging handler that writes to tqdm."""

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a logging message to tqdm.

        Args:
            record (logging.LogRecord): The record containing the log message.
        """
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)


def get_component_logger(
    component: str,
    name: str | None = None,
    level: int = logging.DEBUG,
    tqdm_compatible: bool = False,
) -> logging.Logger:
    """Get a logger for a specific component.

    Args:
        component: Component name (agent, database, etc.)
        name: Optional specific name within component
        level: Logging level (default: DEBUG)
        tqdm_compatible: Whether the logger should be compatible with tqdm

    Returns:
    return setup_logger(
        name=logger_name,
        level=level,
        component=component,
        **kwargs
    )
    """
    logger_name = f"{component}.{name}" if name else component

    logger = logging.getLogger(logger_name)

    # Explicitly set the logger level to the provided level
    logger.setLevel(level)

    # Set the propagate attribute to False to prevent double logging
    logger.propagate = False

    # Clear any existing handlers
    logger.handlers = []

    # Console formatter with more detailed output
    console_formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    if tqdm_compatible:
        console_handler = TqdmLoggingHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
    else:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        stream_handler.setFormatter(console_formatter)
        logger.addHandler(stream_handler)
    return logger
