"""
Helper functions for interacting with the Plant API.

This module provides a set of functions to interact with the Plant API,
including authentication, plant search, and data retrieval operations.
"""

import logging
from typing import Any

import requests
from requests import Response

from src.utils.logging_config import get_component_logger
from src.used_types import ProcessedInteraction

logger = get_component_logger("agent", "tool_helper", level=logging.INFO)


def get_access_token(client_id: str, client_secret: str) -> str:
    """

    Get access token for plant API.

    Args:
        client_id: The client ID for API authentication
        client_secret: The client secret for API authentication

    Returns:
        str: The access token for API requests

    Raises:
        ValueError: If the API request fails or returns invalid data
    """
    url = "https://open.plantbook.io/api/v1/token/"
    credentials: dict[str, str] = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
        "scope": "read",
    }

    try:
        response: Response = requests.post(url, data=credentials, timeout=10)
        response.raise_for_status()

        logger.info("Successfully obtained access token for plant API")
        return str(response.json()["access_token"])
    except requests.exceptions.RequestException as e:
        logger.error("Failed to get access token: %s", str(e))
        raise ValueError(f"Failed to get access token: {str(e)}") from e


def search_plants(
    access_token: str, alias: str, limit: int = 10, offset: int = 0
) -> dict[str, Any] | str:
    """
    Search for plants using the provided alias.


    Args:
        access_token: Valid API access token
        alias: Plant name or alias to search for
        limit: Maximum number of results to return (default: 10)
        offset: Number of results to skip (default: 0)

    Returns:
        Either a dictionary containing search results or an error message string
    """
    url = f"https://open.plantbook.io/api/v1/plant/search?alias={alias}&limit={limit}&offset={offset}"
    headers = {"Authorization": f"Bearer {access_token}"}

    try:
        response: Response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        logger.info("Successfully searched for plants with name: %s", alias)
        return dict(response.json())
    except requests.exceptions.RequestException as e:
        logger.error("Failed to search plants: %s", str(e))
        return "No plants found with that name. Try using the Latin name for better results."


def get_plant_details(access_token: str, pid: str) -> dict[str, Any] | None:
    """
    Get detailed information about a specific plant.

    Args:
        access_token: Valid API access token
        pid: Plant ID (typically Latin name) to look up

    Returns:
        Dictionary containing plant details or None if the request fails
    """
    url = f"https://open.plantbook.io/api/v1/plant/detail/{pid}"
    headers = {"Authorization": f"Bearer {access_token}"}

    try:
        response: Response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        return dict(response.json())
    except requests.exceptions.RequestException as e:
        logger.error("Failed to get plant details: %s", str(e))
        return None
    except ValueError as e:
        logger.error("Invalid JSON response received for plant details: %s", str(e))
        return None


def format_interactions(interactions: list[ProcessedInteraction]) -> str:
    """
    Format interaction data for output.

    Args:
        interactions: List of interaction records to format

    Returns:
        Formatted string containing interaction details
    """
    if not interactions:
        return "No interactions to display."

    formatted_entries = []
    # Iterate through each interaction and format the details
    for interaction in interactions:
        entry = ""
        if time_str := interaction.get("time"):
            entry += f"Time: {time_str}\n"

        if summary := interaction.get("summary"):
            entry += f"Summary: {summary}\n"

        # Get emotionality values with defaults
        if emotionality := interaction.get("emotionality"):
            pleasure = emotionality.get("pleasure")
            arousal = emotionality.get("arousal")
            dominance = emotionality.get("dominance")
            entry += (
                f"Emotionality: Pleasure={pleasure}, Arousal={arousal}, "
                f"Dominance={dominance}\n"
            )

        formatted_entries.append(entry.strip())
    # Join all formatted entries with double newlines
    return "\n\n".join(formatted_entries)
