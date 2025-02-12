"""Centralized logging configuration for the plant monitoring system."""

import logging
import logging.handlers
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from tqdm import tqdm

# Create logs directory structure
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

# Create subdirectories for different components
COMPONENTS = ["agent", "database", "monitoring", "api", "emotional", "metrics", "system"]
for component in COMPONENTS:
    (LOG_DIR / component).mkdir(exist_ok=True)

class TqdmLoggingHandler(logging.Handler):
    """Custom logging handler that writes to tqdm."""
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)

class JSONFormatter(logging.Formatter):
    """Custom formatter for structured JSON logging."""
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "thread": record.threadName,
            "message": record.getMessage(),
        }
        
        # Handle extra attributes safely using __dict__
        extra_fields = {k: v for k, v in record.__dict__.items() 
                       if k not in logging.LogRecord.__dict__}
        if extra_fields:
            log_obj["extra"] = extra_fields
            
        # Handle exception info safely
        if record.exc_info and record.exc_info[0] is not None:
            exc_type = record.exc_info[0]
            exc_value = record.exc_info[1]
            log_obj["exception"] = {
                "type": exc_type.__name__,  # This is now safe since we checked for None
                "message": str(exc_value),
                "stack_trace": self.formatException(record.exc_info)
            }
            
        return json.dumps(log_obj)

def setup_logger(
    name: str,
    level: int = logging.INFO,
    component: str | None = None,
    console: bool = True,
    file: bool = True,
    tqdm_compatible: bool = False,
    json_format: bool = False,
    max_bytes: int = 10_000_000,  # 10MB
    backup_count: int = 5
) -> logging.Logger:
    """Set up a logger with the specified configuration.
    
    Args:
        name: Name of the logger
        level: Logging level
        component: Component name for file organization
        console: Whether to add console output
        file: Whether to add file output
        tqdm_compatible: Whether to use tqdm-compatible console output
        json_format: Whether to use JSON formatting for log files
        max_bytes: Maximum size of each log file before rotation
        backup_count: Number of backup files to keep
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear any existing handlers
    logger.handlers = []
    
    # Create formatters
    if json_format:
        file_formatter = JSONFormatter()
    else:
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(threadName)s - %(message)s'
        )
    console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    if console:
        if tqdm_compatible:
            console_handler = TqdmLoggingHandler()
        else:
            console_handler = logging.StreamHandler()
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
    
    if file:
        # Determine log file paths - one for regular logs, one for metrics
        if component:
            log_dir = LOG_DIR / component
            metrics_dir = LOG_DIR / "metrics" / component
            metrics_dir.mkdir(exist_ok=True)
        else:
            log_dir = LOG_DIR
            metrics_dir = LOG_DIR / "metrics"
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Regular log file
        log_path = log_dir / f"{name}_{timestamp}.log"
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        # Metrics log file (JSON format)
        metrics_path = metrics_dir / f"{name}_metrics_{timestamp}.json"
        metrics_handler = logging.handlers.RotatingFileHandler(
            metrics_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        metrics_handler.setFormatter(JSONFormatter())
        metrics_handler.addFilter(lambda record: hasattr(record, 'extra'))
        logger.addHandler(metrics_handler)
    
    return logger

def get_component_logger(
    component: str,
    name: str | None = None,
    **kwargs: Any
) -> logging.Logger:
    """Get a logger for a specific component with standard configuration.
    
    Args:
        component: Component name (agent, database, etc.)
        name: Optional specific name within component
        **kwargs: Additional arguments for setup_logger
        
    Returns:
        Configured logger instance
    """
    if name:
        logger_name = f"{component}.{name}"
    else:
        logger_name = component
        
    return setup_logger(
        name=logger_name,
        component=component,
        json_format=True,  # Enable JSON formatting by default for better metrics
        **kwargs
    )