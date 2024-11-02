import requests
import logging
from typing import Any

logger = logging.getLogger(__name__)



########## PLANT SEARCH HELPERS ##########
def get_access_token(client_id: str, client_secret: str) -> str:
    url = "https://open.plantbook.io/api/v1/token/"
    data = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
        "scope": "read",
    }
    response = requests.post(url, data=data)
    if response.status_code == 200:
        logger.info("Successfully got access token for plant API")
        return response.json()["access_token"]
    else:
        logger.error("Failed to get access token. error code: {response.status_code}")
        raise ValueError("Failed to get access token for plant API")


def search_plants(
    access_token: str, alias: str, limit: int = 10, offset: int = 0
) -> dict[str, Any] | str:
    url = f"https://open.plantbook.io/api/v1/plant/search?alias={alias}&limit={limit}&offset={offset}"
    headers = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        logger.info(f"Successfully searched for plants with name: {alias}")
        return response.json()
    else:
        logger.error(f"Failed to search plants. error code: {response.status_code}")
        return "You were not able to find any plant with that name, maybe try again using the latin name"


def get_plant_details(access_token: str, pid: str) -> dict | None:
    url = f"https://open.plantbook.io/api/v1/plant/detail/{pid}"
    header = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=header)
    if response.status_code == 200:
        return response.json()
    else:
        logger.error(f"Failed to get plant details. error code: {response.status_code}")
        return None



def tools_condition(state: dict) -> str:
    if isinstance(state, list):
        ai_message = state[-1]
    elif isinstance(state, dict) and (messages := state.get("messages", [])):
        ai_message = messages[-1]
    elif messages := getattr(state, "messages", []):
        ai_message = messages[-1]
    else:
        raise ValueError(f"No messages found in input state to tool_edge: {state}")
    if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
        return "tools"
    return "second_appraise"