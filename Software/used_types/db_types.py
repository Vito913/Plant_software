from typing import TypedDict

class PlantInformation(TypedDict):
    """Type definition for plant information sent to the microcontroller."""

    plant_id: int
    plant_name: str
    plant_species: str

