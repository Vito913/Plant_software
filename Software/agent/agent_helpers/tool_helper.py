"""
This module provides helper functions for interacting with the Plant API.
Functions:
    get_access_token(client_id: str, client_secret: str) -> str:
        Get access token for plant API.
    search_plants() -> dict[str, Any] | str:
        Search for plants using the provided alias.
    get_plant_details(access_token: str, pid: str) -> dict | None:
        Get detailed information about a specific plant using its plant ID (pid).
    tools_condition(state: dict) -> str:
        Determine the condition of tools based on the provided state.
"""
import logging
from typing import Any
import requests

logger = logging.getLogger(__name__)

########## PLANT SEARCH HELPERS ##########
def get_access_token(client_id: str, client_secret: str) -> str:
    """Get access token for plant API"""
    url = "https://open.plantbook.io/api/v1/token/"
    data = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
        "scope": "read",
    }
    response = requests.post(url, data=data, timeout=10)
    if response.status_code == 200:
        logger.info("Successfully got access token for plant API")
        return str(response.json()["access_token"])
    else:
        logger.error("Failed to get access token. error code: {response.status_code}")
        raise ValueError("Failed to get access token for plant API")


def search_plants(
    access_token: str, alias: str, limit: int = 10, offset: int = 0
) -> dict[str, Any] | str:
    """Used to search for plants using the provided alias"""
    url = f"https://open.plantbook.io/api/v1/plant/search?alias={alias}&limit={limit}&offset={offset}"
    headers = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=headers, timeout=10)
    if response.status_code == 200:
        logger.info("Successfully searched for plants with name: %s", alias)
        return dict(response.json())
    else:
        logger.error("Failed to search plants. error code: %s", response.status_code)
        return "You were not able to find any plant with that name, maybe try again using the latin name"


def get_plant_details(access_token: str, pid: str) -> dict | None:
    """Get detailed information about a specific plant using its plant ID (pid)"""
    url = f"https://open.plantbook.io/api/v1/plant/detail/{pid}"
    header = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=header, timeout=15)
    if response.status_code == 200:
        try:
            return dict(response.json())
        except ValueError:
            logger.error("Invalid JSON response received for plant details.")
            return None
    else:
        logger.error("Failed to get plant details. error code: %s", response.status_code)
        return None

def format_interactions(interactions: list[dict[str,Any]]) -> str:
    """Format interaction data for output"""
    formatted = []
    for interaction in interactions:
        formatted.append(
            f"Time: {interaction['time']}\n"
            f"Emotionality: Pleasure={interaction['emotionality']['pleasure']:.2f}, "
            f"Arousal={interaction['emotionality']['arousal']:.2f}, "
            f"Dominance={interaction['emotionality']['dominance']:.2f}\n"
            f"Summary: {interaction['summary']}\n"
        )
    return "\n\n".join(formatted)