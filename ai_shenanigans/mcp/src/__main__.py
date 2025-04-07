"""
Entry point for the Documentation MCP Server.
"""

import logging
import os
import sys

# Add the parent directory to sys.path for absolute imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.main import main

if __name__ == "__main__":
    # Configure root logger
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    logger.info("Starting Documentation MCP Server from entry point")
    main()  # Call main() directly as it now handles the asyncio.run internally
