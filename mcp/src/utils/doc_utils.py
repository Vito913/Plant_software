"""
Utility functions for handling documentation processing.
"""

import json
import logging
import os
from datetime import datetime, timedelta
from urllib.parse import quote_plus

# Configure logging
logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """
    Clean and normalize text content.

    Args:
        text: Text to clean

    Returns:
        Cleaned text
    """
    # Remove excessive whitespace
    text = " ".join(text.split())

    # Remove common unwanted patterns
    replacements = {
        "\t": " ",
        "\\n": "\n",
        "\\t": " ",
        "\\r": "",
        "\xa0": " ",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Normalize newlines
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())

    return text


def generate_search_urls(
    query: str, library: str, docs_urls: dict[str, str]
) -> list[str]:
    """
    Generate search URLs for documentation.

    Args:
        query: Search term
        library: Library name
        docs_urls: Dictionary mapping libraries to their documentation domains

    Returns:
        List of search URLs
    """
    if library not in docs_urls:
        return []

    domain = docs_urls[library]
    encoded_query = quote_plus(query)

    # Common search patterns for different documentation systems
    search_patterns = [
        f"https://{domain}/search?q={encoded_query}",
        f"https://{domain}/search.html?q={encoded_query}",
        f"https://{domain}/search/?q={encoded_query}",
        f"https://{domain}/docs/search?q={encoded_query}",
        f"https://{domain}/en/latest/search.html?q={encoded_query}",
    ]

    # Add direct documentation URLs if they match the query terms
    query_parts = query.lower().split()
    query_path = "-".join(query_parts)

    # Library-specific paths
    if library == "langchain" or library == "langgraph":
        doc_patterns = [
            f"https://{domain}/{query_path}",
            f"https://{domain}/modules/{query_path}",
            f"https://{domain}/api/{query_path}",
        ]
    elif library == "pydantic":
        doc_patterns = [
            f"https://{domain}/usage/{query_path}",
            f"https://{domain}/api-reference/{query_path}",
            f"https://{domain}/migration/{query_path}",
        ]
    else:
        doc_patterns = [
            f"https://{domain}/docs/{query_path}",
            f"https://{domain}/documentation/{query_path}",
            f"https://{domain}/en/latest/{query_path}.html",
        ]

    return search_patterns + doc_patterns


def check_cache(query: str, library: str, cache_dir: str) -> tuple[bool, str | None]:
    """
    Check if documentation is cached.

    Args:
        query: Search term
        library: Library name
        cache_dir: Path to cache directory

    Returns:
        Tuple of (has_cache, cached_content)
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"{library}_{query.replace(' ', '_')}.json")

    try:
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)

                # Check if cache is still valid
                if "timestamp" in data:
                    cache_time = datetime.fromisoformat(data["timestamp"])
                    if datetime.now() - cache_time < timedelta(
                        days=7
                    ):  # 7-day cache validity
                        return True, data.get("content")
    except Exception as e:
        logger.warning(f"Error reading cache file {cache_file}: {e}")

    return False, None


def save_to_cache(content: str, query: str, library: str, cache_dir: str) -> None:
    """
    Save documentation to cache.

    Args:
        content: Documentation content
        query: Search term
        library: Library name
        cache_dir: Path to cache directory
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"{library}_{query.replace(' ', '_')}.json")

    try:
        cache_data = {
            "library": library,
            "query": query,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)

        logger.debug(f"Saved documentation to cache: {cache_file}")
    except Exception as e:
        logger.warning(f"Error saving to cache file {cache_file}: {e}")
