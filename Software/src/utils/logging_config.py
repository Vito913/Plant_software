"""Centralized logging configuration for the plant monitoring system."""

from collections.abc import Mapping
import logging
import sys
from typing import Any

from tqdm import tqdm


class TqdmLoggingHandler(logging.Handler):
    """Custom logging handler that writes to tqdm."""

    def __init__(self, color_config: dict[str, str] | None = None) -> None:
        """Initialize the TqdmLoggingHandler.

        Args:
            color_config: Dictionary mapping logging levels to ANSI color codes
        """
        super().__init__()
        self.color_config = color_config or {}

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a logging message to tqdm.

        Args:
            record: The record containing the log message
        """
        try:
            msg = self.format(record)

            # Apply color if configured for this level
            if record.levelname in self.color_config:
                msg = f"{self.color_config[record.levelname]}{msg}\033[0m"

            tqdm.write(msg, end="\n")
            self.flush()
        except OSError:
            self.handleError(record)


# ANSI color codes for terminal output
COLORS = {
    "BLACK": "\033[30m",
    "RED": "\033[31m",
    "GREEN": "\033[32m",
    "YELLOW": "\033[33m",
    "BLUE": "\033[34m",
    "MAGENTA": "\033[35m",
    "CYAN": "\033[36m",
    "WHITE": "\033[37m",
    "BOLD": "\033[1m",
    "RESET": "\033[0m",
}

# Default color configuration for different logging levels
DEFAULT_COLORS = {
    "DEBUG": COLORS["BLUE"],
    "INFO": COLORS["GREEN"],
    "WARNING": COLORS["YELLOW"],
    "ERROR": COLORS["RED"],
    "CRITICAL": COLORS["BOLD"] + COLORS["RED"],
}

# Store agent-specific colors to ensure visual distinction
AGENT_COLORS: dict[str, str] = {}
AVAILABLE_COLORS = [COLORS["CYAN"], COLORS["MAGENTA"], COLORS["BLUE"], COLORS["GREEN"], COLORS["YELLOW"]]

# Central logging configuration
_log_config: dict[str, Any] = {
    "default_level": logging.INFO,
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "date_format": "%Y-%m-%d %H:%M:%S",
    "use_colors": True,
    "tqdm_handler": True,
}


def configure_logging(config: Mapping[str, Any]) -> None:
    """Configure global logging settings.

    Args:
        config: Dictionary with configuration options
    """
    for key, value in config.items():
        if key in _log_config:
            _log_config[key] = value

    # Configure root logger with new settings
    root = logging.getLogger()
    root.setLevel(_log_config["default_level"])


def get_component_logger(
    component: str,
    name: str | None = None,
    *,
    tqdm_compatible: bool = False,
    level: int = logging.INFO,
) -> logging.Logger:
    """Get a logger for a specific component.

    Args:
        component: Component name (agent, database, etc.)
        name: Optional specific name within component
        tqdm_compatible: Whether the logger should be compatible with tqdm
        level: Logging level (default: INFO)

    Returns:
        logging.Logger: The configured logger instance
    """
    logger_name = f"{component}.{name}" if name else component

    logger = logging.getLogger(logger_name)

    # Explicitly set the logger level to the provided level
    logger.setLevel(level)

    # Set the propagate attribute to False to prevent double logging
    logger.propagate = False

    # Clear any existing handlers
    logger.handlers = []

    # Determine the color for this component/agent if it's an agent
    component_color = None
    if component == "agent" and _log_config["use_colors"]:
        if name and name not in AGENT_COLORS:
            # Assign a new color to this agent
            color_index = len(AGENT_COLORS) % len(AVAILABLE_COLORS)
            AGENT_COLORS[name] = AVAILABLE_COLORS[color_index]

        if name and name in AGENT_COLORS:
            component_color = AGENT_COLORS[name]

    # Create custom color configuration for this logger
    color_config = None
    if _log_config["use_colors"]:
        color_config = DEFAULT_COLORS.copy()
        # Apply component-specific color if available
        if component_color:
            for level_name in color_config:
                color_config[level_name] = component_color

    # Create formatter with configured format
    console_formatter = logging.Formatter(
        fmt=_log_config["format"],
        datefmt=_log_config["date_format"],
    )

    if tqdm_compatible and _log_config["tqdm_handler"]:
        console_handler = TqdmLoggingHandler(color_config=color_config)
        console_handler.setLevel(level)
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
    else:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(console_formatter)
        logger.addHandler(stream_handler)

    return logger
