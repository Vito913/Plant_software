
from datetime import datetime, timedelta

from used_types.flag_types import FlagList


class Cache:
    def __init__(self,duration:timedelta) -> None:
        self.duration = duration
        self.sensor_data: dict[int, tuple[dict[str, float| int], datetime]] = {}
        self.flag_data: dict[int, tuple[FlagList,datetime]] = {}
    
    def get_sensor_data(self, plant_id:int) -> dict[str, float | int] | None:
        if plant_id in self.sensor_data:
            data,timestamp = self.sensor_data[plant_id]
            if datetime.now() -  timestamp < self.duration:
                return data
        return None
    
    def set_sensor_data(self, plant_id:int, data:dict[str, float | int]) -> dict[str, float | int] |None:
        self.sensor_data[plant_id] = (data, datetime.now())
    
    def get_flag_data(self, plant_id:int) -> FlagList | None:
        if plant_id in self.flag_data:
            data,timestamp = self.flag_data[plant_id]
            if datetime.now() -  timestamp < self.duration:
                return data
        return None

    def set_flag_data(self, plant_id:int, data:FlagList) -> FlagList | None:
        self.flag_data[plant_id] = (data, datetime.now())
    
    def cleanup(self) -> None:
        current_time = datetime.now()
        self.sensor_data = {
            k: v for k, v in self.sensor_data.items() 
            if current_time - v[1] < self.duration
        }
        self.flag_data = {
            k: v for k, v in self.flag_data.items() 
            if current_time - v[1] < self.duration
        }
