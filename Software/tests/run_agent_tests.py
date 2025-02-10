"""Script to run agent tests with the TestRunner."""

import argparse
import logging
from datetime import timedelta

from test_runner import TestRunner

def main() -> None:
    """Main function to run agent tests."""
    parser = argparse.ArgumentParser(
        description="Run agent tests with simulated time and flag tracking"
    )
    parser.add_argument(
        "--config",
        default="./json/agent_config.json",
        help="Path to agent configuration file"
    )
    parser.add_argument(
        "--output-dir",
        default="./test_results",
        help="Directory to store test results"
    )
    parser.add_argument(
        "--time-step",
        type=int,
        default=30,
        help="Time step in minutes between condition checks"
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Replay flags from previous runs"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    # Create and run test runner
    runner = TestRunner(
        config_path=args.config,
        flags_file=args.flags_file,
        time_step=timedelta(minutes=args.time_step)
    )
    

    runner.run_all_agents(replay_flags=args.replay)
    
if __name__ == "__main__":
    main() 