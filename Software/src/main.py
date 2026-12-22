#!/usr/bin/env python3
"""Main entry point for the Plant Monitoring System CLI.

This script provides a unified interface for all plant monitoring commands,
supporting both direct CLI usage and environment variable configuration for Docker.
"""

import os
import sys
from typing import Any

from src.init.command_router import main


def get_env_args() -> list[str]:
    """Convert environment variables to command-line arguments.

    Returns:
        List[str]: List of command-line arguments constructed from environment variables.
    """
    cmd_args: list[str] = ["simulate"]  # Default command
    env_vars: dict[str, Any] = {
        "CONFIG_PATH": "--config",
        "FLAGS_PATH": "--flags",
        "AGENT_ID": "--agent-id",
        "RUN_MODE": "--mode",
        "DURATION": "--duration",
        "RUN_NAME": "--run-name",
        "REPEAT": "--repeat",
        "VERBOSE": "--verbose",
        "RUN_SIMULATION": "--dry-run",
    }

    # Add arguments from environment variables if they're set
    for env_var, arg_name in env_vars.items():
        if env_var in os.environ:
            value = os.environ[env_var]
            # Handle flag arguments (boolean flags)
            if env_var in {"VERBOSE", "RUN_SIMULATION"}:
                if value.lower() in {"true", "1", "yes"}:
                    cmd_args.append(arg_name)
            else:
                cmd_args.extend((arg_name, value))

    return cmd_args


if __name__ == "__main__":
    # Use environment variables if no command-line args are provided
    if len(sys.argv) <= 1 and any(key in os.environ for key in ["CONFIG_PATH", "FLAGS_PATH", "RUN_MODE"]):
        sys.argv.extend(get_env_args())

    main()
