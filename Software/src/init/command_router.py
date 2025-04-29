"""Command router module for Plant Monitoring System.

This module serves as the main entry point for the plant monitoring CLI,
providing different operation modes:
- record: Records agent behavior and plant data for a specified duration
- live: Runs the live plant monitoring system
- simulate: Runs simulations using configuration files

Each command has specific parameters and can be run with verbose logging.
The module handles argument parsing, command routing, and proper error handling.
This module uses the unified PlantRunner to execute all commands.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Literal, NoReturn

from src.utils.logging_config import get_component_logger

from .plant_runner import PlantRunner


def run_recorder(logger: logging.Logger, duration: int, verbose: bool, output_dir: str | None = None) -> None:
    """Run the recorder for the specified duration.

    Args:
        logger: Logger instance for this function
        duration: Recording duration in hours
        verbose: Whether to enable verbose logging
        output_dir: Directory to save output data
    """
    try:
        logger.info("Starting recording session for %s hours", duration)
        runner = PlantRunner(run_mode="record", verbose=verbose, output_dir=output_dir)
        runner.run_recorder(duration=duration)
    except Exception:
        logger.exception("Error running recorder")
        sys.exit(1)


def run_live_system(logger: logging.Logger, verbose: bool, output_dir: str | None = None) -> None:
    """Run the live plant monitoring system.

    Args:
        logger: Logger instance for this function
        verbose: Whether to enable verbose logging
        output_dir: Directory to save output data
    """
    try:
        logger.info("Starting live system")
        runner = PlantRunner(run_mode="live", verbose=verbose, output_dir=output_dir)
        runner.run_live_system()
    except Exception:
        logger.exception("Error running live system")
        sys.exit(1)


def run_simulation(
    logger: logging.Logger,
    verbose: bool,
    config_path: str | Path | None = None,
    flags_path: str | Path | None = None,
    agent_id: int | None = None,
    mode: Literal["sequential", "concurrent", "flags-concurrent"] = "sequential",
    duration: int = 60,
    *,
    dry_run: bool = False,
    output_dir: str | None = None,
) -> None:
    """Run the simulation with the specified parameters.

    This function initializes a PlantRunner with the provided parameters and runs
    the simulation according to the specified mode.

    Args:
        logger: Logger instance for this function
        verbose: Whether to enable verbose logging
        config_path: Path to agent configuration file (default: None, will use "./configs/agent_config.json")
        flags_path: Path to flags file (default: None, will use "./configs/finalized_flags.json")
        agent_id: Specific agent ID to run (default: None, runs all agents)
        mode: Execution mode - "sequential", "concurrent", or "flags-concurrent" (default: "sequential")
        duration: Duration in seconds for concurrent execution modes (default: 60)
        dry_run: Whether to spoof the sensors by not sending MQTT messages (default: False)
        output_dir: Directory to save output data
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

        # Initialize a unified PlantRunner with simulation mode
        runner = PlantRunner(run_mode="simulate", verbose=verbose, simulation_mode=dry_run, output_dir=output_dir)

        # Run the simulation with the provided parameters
        runner.run_simulation(
            config_path=config_path_arg,
            flags_path=flags_path_arg,
            agent_id=agent_id,
            mode=mode,
            duration=duration,
        )

    except FileNotFoundError:
        logger.exception("File not found")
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

    # Create all parsers
    live_parser = subparsers.add_parser("live", help="Run the live monitoring system")
    record_parser = subparsers.add_parser("record", help="Record agent behavior and plant monitoring")
    simulate_parser = subparsers.add_parser("simulate", help="Run simulation using flag files")

    # Add record parser commands
    record_parser.add_argument(
        "--duration",
        "-d",
        type=int,
        required=True,
        help="Duration of the monitoring session in hours",
    )
    record_parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Enable verbose logging",
    )

    # Add arguments for the "live" command
    live_parser.add_argument(
        "--verbose",
        "-v",
        default=False,
        action="store_true",
        help="Enable verbose logging",
    )

    # Add arguments for the "simulate" command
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
    simulate_parser.add_argument(
        "--dry-run",
        "-sm",
        action="store_true",
        help="Spoof the sensors by not sending MQTT messages (useful for testing without hardware)",
    )
    simulate_parser.add_argument(
        "--verbose",
        "-v",
        default=False,
        action="store_true",
        help="Enable verbose logging",
    )

    # Add output directory argument to all commands
    for subparser in (live_parser, record_parser, simulate_parser):
        subparser.add_argument(
            "--output-dir",
            type=str,
            default=None,
            help="Directory to save output data (overrides default/output). Can also be set with OUTPUT_DIR env var.",
        )

    # Parse arguments
    args = parser.parse_args()

    # Initialize logger with the appropriate level based on verbose flag
    logger = get_component_logger(
        component="system",
        name="command_router",
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
    )

    # Command routing
    if args.command == "record":
        run_recorder(logger=logger, duration=args.duration, verbose=args.verbose, output_dir=args.output_dir)
    elif args.command == "live":
        run_live_system(logger=logger, verbose=args.verbose, output_dir=args.output_dir)
    elif args.command == "simulate":
        run_simulation(
            logger=logger,
            verbose=args.verbose,
            config_path=args.config,
            flags_path=args.flags,
            agent_id=args.agent_id,
            mode=args.mode,
            duration=args.duration,
            dry_run=args.dry_run,
            output_dir=args.output_dir,
        )
    else:
        parser.print_help()
        sys.exit(1)

    sys.exit(0)
