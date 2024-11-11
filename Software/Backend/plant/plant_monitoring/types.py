from typing import TypedDict

class SensorData(TypedDict):
    """
    TypedDict for sensor data.
    Attributes:
        temperature (Optional[float]): The temperature reading from the sensor.
        humidity (Optional[float]): The humidity reading from the sensor.
        soil_moisture (Optional[float]): The soil moisture reading from the sensor.
        light (Optional[float]): The light level reading from the sensor.
        shock (Optional[float]): The shock event reading from the sensor.
    """
    temperature: float | None
    humidity: float | None
    soil_moisture: float | None
    light: float | None
    shock: float | None


class Flags(TypedDict):
    """
    A TypedDict class representing a collection of flags.

    Attributes:
        flag (list[str]): A list of string flags.
    """
    flag: list[str]

