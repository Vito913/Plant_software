#!/usr/bin/env python
"""
Startup script for the Documentation MCP Server.
This script ensures the environment is set up correctly for relative imports.
"""

import os
import sys

# Add the parent directory to Python's module path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# Import and run the main function from src.main
from src.main import main

if __name__ == "__main__":
    main()
