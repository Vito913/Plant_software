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
    return datetime.now().strftime("%H:%M:%S")
    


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

access_token = get_access_token(API_KEY, API_SECRET)
if access_token:
    plant = search_plants(access_token, "rose")
    for i, plant in enumerate(plant["results"]):
        print(f"{i+1}: {plant['display_pid']}")
    index = int(input("Enter the number of the plant you want details for: ")) - 1
    if 0 <= index < len(plant["results"]):
        pid = plant["results"][index]["pid"]
        details = get_plant_details(access_token, pid)
        print(details)
    else:
        print("Invalid selection.")