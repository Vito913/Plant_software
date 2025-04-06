"""
Configuration settings for the documentation MCP server.
"""

import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# Path for caching documentation
CACHE_DIR = os.path.join(BASE_DIR, "data", "doc_cache")

# Documentation URLs for each library
DOCS_URLS = {
    "langchain": "python.langchain.com/docs/",
    "langgraph": "python.langchain.com/docs/langgraph",  # LangGraph is part of LangChain docs
    "pydantic": "docs.pydantic.dev/latest",
    "fastapi": "fastapi.tiangolo.com",
    "openai": "platform.openai.com/docs",
    "chroma": "docs.trychroma.com/docs/overview/introduction",
    "Transformers": "huggingface.co/docs/transformers/index",
    "flask": "flask.palletsprojects.com/en/stable/",
    "ruff": "docs.astral.sh/ruff/",
}

# Cache settings
CACHE_ENABLED = True
CACHE_EXPIRY_DAYS = 15  # Number of days before a cache entry expires

# Server settings
SERVER_HOST = "localhost"
SERVER_PORT = 8000
DEBUG = True

# Request settings
REQUEST_TIMEOUT = 10  # Timeout for HTTP requests in seconds
MAX_CONCURRENT_REQUESTS = 5  # Maximum number of concurrent HTTP requests

# Content extraction settings
MAX_CONTENT_LENGTH = 50000  # Maximum length of content to extract from a single page
