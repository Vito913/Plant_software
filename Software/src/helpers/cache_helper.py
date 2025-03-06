from datetime import timedelta, datetime

from .time_helpers import get_time

type SensorData = dict[str, float | int]
type SensorCache = dict[int, tuple[SensorData, datetime]]


class Cache:
    def __init__(self, duration: timedelta) -> None:
        self.duration = duration
        self.sensor_data: SensorCache = {}

    def get_sensor_data(self, plant_id: int) -> SensorData | None:
        if plant_id in self.sensor_data:
            data, timestamp = self.sensor_data[plant_id]
            if get_time() - timestamp < self.duration:
                return data
            else:
                del self.sensor_data[plant_id]
        return None

    def set_sensor_data(self, plant_id: int, data: SensorData) -> None:
        self.sensor_data[plant_id] = (data, get_time())

    def clear_expired_data(self) -> None:
        current_time = get_time()
        for plant_id in list(self.sensor_data.keys()):
            _, timestamp = self.sensor_data[plant_id]
            if current_time - timestamp >= self.duration:
                del self.sensor_data[plant_id]
