"""Command router module for Plant Monitoring System.

This module serves as the main entry point for the plant monitoring CLI,
providing different operation modes:
- record: Records agent behavior and plant data for a specified duration
- live: Runs the live plant monitoring system
- simulate: Runs simulations using configuration files

Each command has specific parameters and can be run with verbose logging.
The module handles argument parsing, command routing, and proper error handling.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import NoReturn

from src.utils.logging_config import get_component_logger

from .record import recorder as record_module
from .regular_run import main as live_main_module
from .run_with_files import TestRunner


def run_recorder(logger: logging.Logger, duration: int, verbose: bool) -> None:
    """Run the recorder for the specified duration.

    Args:
        logger: Logger instance for this function
        duration: Recording duration in hours
        verbose: Whether to enable verbose logging
    """
    try:
        logger.info("Starting recording session for %s hours", duration)
        record_module(duration=duration, verbose=verbose)
    except Exception:
        logger.exception("Error running recorder")
        sys.exit(1)


def run_live_system(logger: logging.Logger, verbose: bool) -> None:
    """Run the live plant monitoring system.

    Args:
        logger: Logger instance for this function
        verbose: Whether to enable verbose logging
    """
    try:
        logger.info("Starting live system")
        live_main_module(verbose=verbose)
    except Exception:
        logger.exception("Error running live system")
        sys.exit(1)


def run_simulation(
    logger: logging.Logger,
    verbose: bool,
    config_path: str | Path | None = None,
    flags_path: str | Path | None = None,
    agent_id: int | None = None,
    mode: str = "sequential",
    duration: int = 60,
) -> None:
    """Run the simulation with the specified parameters.

    This function initializes a TestRunner with the provided paths and runs agents
    according to the specified mode.

    Args:
        logger: Logger instance for this function
        verbose: Whether to enable verbose logging
        config_path: Path to agent configuration file (default: None, will use "./configs/agent_config.json")
        flags_path: Path to flags file (default: None, will use "./configs/finalized_flags.json")
        agent_id: Specific agent ID to run (default: None, runs all agents)
        mode: Execution mode - "sequential", "concurrent", or "flags-concurrent" (default: "sequential")
        duration: Duration in seconds for concurrent execution modes (default: 60)
    """
    try:
        # Define default paths
        default_config_path = Path("./configs/agent_config.json")
        default_flags_path = Path("./configs/finalized_flags.json")

        # Convert path strings to Path objects if provided
        config_path_arg = Path(config_path) if config_path else default_config_path
        flags_path_arg = Path(flags_path) if flags_path else default_flags_path

        # Log the paths and mode being used
        logger.info("Using config path: %s", config_path_arg.absolute())
        logger.info("Using flags path: %s", flags_path_arg.absolute())
        logger.info("Running in %s mode with duration %d seconds", mode, duration)

        # Check if files exist before initializing the runner
        if not config_path_arg.exists():
            logger.warning("Config file not found at: %s", config_path_arg.absolute())
            # List available JSON files in the config directory
            parent_dir = config_path_arg.parent
            available_files = list(parent_dir.glob("*.json"))
            if available_files:
                logger.info("Available JSON files in config directory: %s", [f.name for f in available_files])

        if not flags_path_arg.exists():
            logger.warning("Flags file not found at: %s", flags_path_arg.absolute())
            # List available JSON files in the flags directory
            parent_dir = flags_path_arg.parent
            available_files = list(parent_dir.glob("*.json"))
            if available_files:
                logger.info("Available JSON files in flags directory: %s", [f.name for f in available_files])

        # Initialize the TestRunner with resolved paths
        runner = TestRunner(
            config_path=config_path_arg,
            flags_path=flags_path_arg,
            verbose=verbose,
        )

        if agent_id is not None:
            # If a specific agent ID is provided, run only that agent regardless of mode
            logger.info("Running simulation for specific agent ID: %s", agent_id)
            configs = runner.load_config()
            target_config = next((config for config in configs if config["agent_id"] == agent_id), None)

            if target_config:
                runner.run_agent(target_config)
            else:
                logger.error("Agent ID %s not found in config file", agent_id)
                sys.exit(1)

        # Run according to the specified mode
        if mode == "concurrent":
            logger.info("Running all agents concurrently for %d seconds", duration)
            runner.run_all_agents_concurrently(duration=duration)
        elif mode == "flags-concurrent":
            logger.info("Processing all flags concurrently for all agents")
            runner.process_flags_concurrently()  # No duration needed for flag processing
        else:  # sequential mode
            logger.info("Running all agents sequentially")
            runner.run_all_agents()

    except FileNotFoundError as e:
        logger.exception("File not found: %s", str(e))
        sys.exit(1)
    except json.JSONDecodeError:
        logger.exception("Invalid JSON file")
        sys.exit(1)
    except Exception:
        logger.exception("Error running simulation")
        sys.exit(1)


def main() -> NoReturn:
    """Main entry point for the plant monitoring CLI.

    Parses arguments and routes to the appropriate command.
    This function never returns normally as it always exits the program.
    """
    # Create the top-level parser
    parser = argparse.ArgumentParser(
        prog="plant-monitor",
        description="Plant Monitoring System Command Line Interface",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # Create parser for the "record" command
    record_parser = subparsers.add_parser("record", help="Record agent behavior and plant monitoring")
    record_parser.add_argument(
        "--duration",
        "-d",
        type=int,
        required=True,
        help="Duration of the monitoring session in hours",
    )
    record_parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    # Create parser for the "live" command
    live_parser = subparsers.add_parser("live", help="Run the live monitoring system")
    live_parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    # Create parser for the "simulate" command
    simulate_parser = subparsers.add_parser("simulate", help="Run simulation using flag files")
    simulate_parser.add_argument(
        "--config",
        "-c",
        type=str,
        help="Path to agent configuration file (default: ./configs/agent_config.json)",
    )
    simulate_parser.add_argument(
        "--flags",
        "-f",
        type=str,
        help="Path to flags file (default: ./configs/finalized_flags.json)",
    )
    simulate_parser.add_argument(
        "--agent-id",
        "-a",
        type=int,
        help="Specific agent ID to run (runs all agents if not specified)",
    )
    simulate_parser.add_argument(
        "--mode",
        "-m",
        type=str,
        choices=["sequential", "concurrent", "flags-concurrent"],
        default="sequential",
        help="Execution mode (default: sequential)",
    )
    simulate_parser.add_argument(
        "--duration",
        "-t",
        type=int,
        default=60,
        help="Duration in seconds for concurrent execution modes (default: 60)",
    )
    simulate_parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    # Parse arguments
    args = parser.parse_args()

    # Initialize logger with the appropriate level based on verbose flag
    log_level = logging.DEBUG if getattr(args, "verbose", False) else logging.INFO
    logger = get_component_logger(
        component="system",
        name="command_router",
        tqdm_compatible=False,
        level=log_level,
    )

    # Command routing
    if args.command == "record":
        run_recorder(logger=logger, duration=args.duration, verbose=args.verbose)
    elif args.command == "live":
        run_live_system(logger=logger, verbose=args.verbose)
    elif args.command == "simulate":
        run_simulation(
            logger=logger,
            config_path=args.config,
            flags_path=args.flags,
            agent_id=args.agent_id,
            mode=args.mode,
            duration=args.duration,
            verbose=args.verbose,
        )
    else:
        parser.print_help()
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
