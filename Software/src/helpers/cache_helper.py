"""Module for managing caching of sensor data with expiration time functionality."""

from datetime import datetime, timedelta

from src.utils.time_utils import get_time

type SensorData = dict[str, float | int]
type SensorCache = dict[int, tuple[SensorData, datetime]]


class Cache:
    """A class for caching sensor data with expiration functionality.

    This cache stores sensor data associated with plant IDs and automatically
    expires entries after a specified duration.

    Attributes:
        duration (timedelta): The time period after which cached data expires.
        sensor_data (SensorCache): Dictionary storing sensor data and timestamps.
    """

    def __init__(self, duration: timedelta) -> None:
        """Initialize the Cache with a specified duration.

        Args:
            duration (timedelta): The time period after which cached data expires.
        """
        self.duration = duration
        self.sensor_data: SensorCache = {}

    def get_sensor_data(self, plant_id: int) -> SensorData | None:
        """Retrieve sensor data for a specific plant if available and not expired.

        Args:
            plant_id (int): The ID of the plant to get data for.

        Returns:
            SensorData | None: The sensor data if available and not expired, None otherwise.
        """
        if plant_id in self.sensor_data:
            data, timestamp = self.sensor_data[plant_id]
            if get_time() - timestamp < self.duration:
                return data
            del self.sensor_data[plant_id]
        return None

    def set_sensor_data(self, plant_id: int, data: SensorData) -> None:
        """Store sensor data for a specific plant with the current timestamp.

        Args:
            plant_id (int): The ID of the plant to store data for.
            data (SensorData): The sensor data to cache.
        """
        self.sensor_data[plant_id] = (data, get_time())

    def clear_expired_data(self) -> None:
        """Remove all expired entries from the cache.

        This method iterates through all cached entries and removes any
        that have exceeded the specified duration.
        """
        current_time = get_time()
        for plant_id in list(self.sensor_data.keys()):
            _, timestamp = self.sensor_data[plant_id]
            if current_time - timestamp >= self.duration:
                del self.sensor_data[plant_id]
