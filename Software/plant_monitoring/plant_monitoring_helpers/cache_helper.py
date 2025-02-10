from datetime import timedelta, datetime
from helpers import get_time

SensorData = dict[str, float | int]
SensorCache = dict[int, tuple[SensorData, datetime]]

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
