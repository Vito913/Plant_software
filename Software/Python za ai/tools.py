from langchain.agents import tool
import datetime
import requests
import json

with open ("plant_keys.json", "r") as f:
    templates = json.load(f)
    API_KEY = templates["API_KEY"]
    API_SECRET = templates["API_SECRET"]
## Add a tool that can get the sensor information from the ESP32

## Add a tool that can interact with openplantbook and get the plant information

## Tool to get the exact time

@tool
def get_time():
    """Return the current time in the format HH:MM:SS

    Returns:
        datetime: The current time
    """
    now = datetime.datetime.now()
    return now.strftime("%H:%M:%S")

def get_access_token(client_id, client_secret):
    url = "https://open.plantbook.io/api/v1/token/"
    data = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
        "scope": "read"
    }
    response = requests.post(url, data=data)
    if response.status_code == 200:
        return response.json()["access_token"]
    else:
        print("Failed to get access token. error code: {}".format(response.status_code))
        return None

def search_plants(access_token, alias, limit=10, offset=0):
    url = f"https://open.plantbook.io/api/v1/plant/search?alias={alias}&limit={limit}&offset={offset}"
    headers = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        print("Failed to search plants. error code: {}".format(response.status_code))
        return None

def get_plant_details(access_token,pid):
    url = f"https://open.plantbook.io/api/v1/plant/detail/{pid}"
    header = {"Authorization": f"Bearer {access_token}"}
    response = requests.get(url, headers=header)
    if response.status_code == 200:
        return response.json()
    else:
        print("Failed to get plant details. error code: {}".format(response.status_code))
        return None


@tool
def get_plant_info(plant_name):
    """Gets the information about a plant and its optimal conditions for growth
    Args:
        plant_name (str): The name of the plant to get the information for
    Returns:
        Map: A map containing the information about the plant
    """
    # Gets the token for the api
    token =get_access_token(API_KEY, API_SECRET)
    
    ## Add a way to select the pid from the name of a plant
    search_results = search_plants(token, plant_name)
    pid = search_results["results"][0]["pid"]

    if token:
        return get_plant_details(token, pid)
    else:
        return "no plant with that pid found"

def get_tools():
    return [get_time, get_plant_info]

