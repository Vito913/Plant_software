"""Used to route commands to different modules in the plant monitoring system."""

import argparse
from pathlib import Path
import sys
from typing import NoReturn

from src.init.record import recorder as record_module
from src.init.regular_run import main as live_main_module
from src.init.run_with_files import TestRunner
from src.utils.logging_config import get_component_logger

logger = get_component_logger(component="cli", name=None, tqdm_compatible=False)


def run_recorder(duration: int, verbose: bool) -> None:
    """Run the recorder for the specified duration.

    Args:
        duration: Recording duration in hours
        verbose: Whether to enable verbose logging
    """
    try:
        logger.info("Starting recording session for %s hours with verbose=%s", duration, verbose)
        record_module(duration=duration, verbose=verbose)
    except KeyboardInterrupt:
        logger.exception("Recording session interrupted")
        sys.exit(1)


def run_live_system(verbose: bool) -> None:
    """Run the live plant monitoring system.

    Args:
        verbose: Whether to enable verbose logging
    """
    try:
        logger.info("Starting live system with verbose=%s", verbose)
        live_main_module(verbose=verbose)
    except Exception:
        logger.exception("Error running simulation")
        sys.exit(1)


def run_simulation(
    verbose: bool,
    config_path: Path | None = None,
    flags_path: Path | None = None,
    agent_id: int | None = None,
) -> None:
    """Run the simulation with the specified parameters.

    Args:
        verbose: Whether to enable verbose logging
        config_path: Path to agent configuration file
        flags_path: Path to flags file
        agent_id: Specific agent ID to run (None runs all agents)
    """
    try:
        logger.info("Starting simulation with agent_id=%s, verbose=%s", agent_id, verbose)
        if config_path is None:
            config_path = Path("./configs/agent_config.json")
        if flags_path is None:
            flags_path = Path("./configs/flags.json")
        runner = TestRunner(config_path=config_path, flags_path=flags_path, verbose=verbose)

        if agent_id is not None:
            # Run a specific agent if agent_id is provided
            configs = runner.load_config()
            for config in configs:
                if config["agent_id"] == agent_id:
                    runner.run_agent(config)
                    break
            else:
                logger.error("Agent ID %s not found in config", agent_id)
                sys.exit(1)
        else:
            # Run all agents
            runner.run_all_agents()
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
    record_parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    # Create parser for the "live" command
    live_parser = subparsers.add_parser("live", help="Run the live monitoring system")
    live_parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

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
        help="Path to flags file (default: ./configs/flags.json)",
    )
    simulate_parser.add_argument(
        "--agent-id",
        "-a",
        type=int,
        help="Specific agent ID to run (runs all agents if not specified)",
    )
    simulate_parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    # Parse arguments
    args = parser.parse_args()

    # Command routing
    if args.command == "record":
        run_recorder(duration=args.duration, verbose=args.verbose)
    elif args.command == "live":
        run_live_system(verbose=args.verbose)
    elif args.command == "simulate":
        config_path = Path(args.config) if args.config else None
        flags_path = Path(args.flags) if args.flags else None
        run_simulation(config_path=config_path, flags_path=flags_path, agent_id=args.agent_id, verbose=args.verbose)
    else:
        parser.print_help()
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
