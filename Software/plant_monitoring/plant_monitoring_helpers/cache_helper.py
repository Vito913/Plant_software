from datetime import datetime, timedelta

class Cache:
    def __init__(self, duration: timedelta) -> None:
        self.duration = duration
        self.sensor_data: dict[int, tuple[dict[str, float | int], datetime]] = {}
    
    def get_sensor_data(self, plant_id: int) -> dict[str, float | int] | None:
        if plant_id in self.sensor_data:
            data, timestamp = self.sensor_data[plant_id]
            if datetime.now() - timestamp < self.duration:
                return data
            else:
                del self.sensor_data[plant_id]
        return None
    
    def set_sensor_data(self, plant_id: int, data: dict[str, float | int]) -> None:
        self.sensor_data[plant_id] = (data, datetime.now())
