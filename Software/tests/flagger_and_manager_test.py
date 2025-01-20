import time
import unittest
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta

from database import DatabasePool
from plant_monitoring.plant_monitoring_system import PlantMonitoringSystem
from plant_monitoring.plant_system_manager import PlantSystemManager
from used_types import FlagList
import plant_monitoring.flagger as flagger

from plant_monitoring.flagger import (
    get_sensor_data,
    get_all_flags,
    check_immediate_conditions,
    check_environmental_status,
    check_trends,
)

class TestFlagger(unittest.TestCase):
    def setUp(self) -> None:
        self.db = MagicMock(spec=DatabasePool)
        self.plant_id = 1
        self.last_watered: datetime = datetime.now() - timedelta(days=1)
        self.recent_flags:list[tuple[FlagList,datetime]] = []

    @patch("plant_monitoring.flagger.get_current_readings")
    def test_get_sensor_data_with_cache(self, mock_get_current_readings: MagicMock) -> None:
        # Set up cached data
        cache_time = datetime.now()
        cached_data:dict[str, int| float] = {
            "temperature": 25.0,
            "humidity": 60.0,
            "soil_moisture": 25.0,
            "light": 1000.0,
            "shock": 0,
            "light_red": 20.0,
            "light_green": 50.0,
            "light_blue": 30.0,
            "light_clear": 20.0,

        }

        flagger._sensor_cache[self.plant_id] = (cached_data, cache_time)
        # Call the function
        result: dict[str, float | int] = get_sensor_data(db=self.db, plant_id=self.plant_id)

        # Verify that get_current_readings was not called
        mock_get_current_readings.assert_not_called()
        self.assertEqual(result, cached_data)

    @patch("plant_monitoring.flagger.get_current_readings")
    def test_get_sensor_data_without_cache(self, mock_get_current_readings: MagicMock) -> None:
        # Invalidate cache
        past_time = datetime.now() - timedelta(minutes=15)
        flagger._sensor_cache[self.plant_id] = (
            {
                "timestamp": past_time.timestamp(),
                "temperature": 25.0,
                "humidity": 50.0,
                "soil_moisture": 30.0,
                "light": 300.0,
                "shock": 0.0,
                "light_red": 0.0,
                "light_green": 0.0,
                "light_blue": 0.0,
                "light_clear": 0.0,
                "color_temperature": 0.0,
            },
            past_time,
        )

        # Mock sensor readings
        mock_readings = {"temperature": 26}
        mock_get_current_readings.return_value = mock_readings

        # Call the function
        result = get_sensor_data(self.db, self.plant_id)

        # Verify that get_current_readings was called
        mock_get_current_readings.assert_called_once_with(self.db, self.plant_id)
        self.assertEqual(result, mock_readings)

    @patch("plant_monitoring.flagger.check_immediate_conditions")
    @patch("plant_monitoring.flagger.check_environmental_status")
    @patch("plant_monitoring.flagger.check_trends")
    def test_get_all_flags(
        self,
        mock_check_trends: MagicMock,
        mock_check_environmental_status: MagicMock,
        mock_check_immediate_conditions: MagicMock,
    ) -> None:
        # Mock flag functions
        mock_check_immediate_conditions.return_value = FlagList({"flag": ["mv"]})
        mock_check_environmental_status.return_value = FlagList({"flag": ["sm"]})
        mock_check_trends.return_value = FlagList({"flag": ["lt"]})

        # Call the function
        result = get_all_flags(
            self.db, self.plant_id, self.last_watered, self.recent_flags
        )

        # Verify the combined flags
        expected_flags = FlagList({"flag": ["mv", "sm", "lt"]})
        self.assertEqual(result, expected_flags)
    
    
    @patch("plant_monitoring.flagger.get_current_readings")
    @patch("plant_monitoring.flagger.check_shock_events")
    @patch("plant_monitoring.flagger.check_humidity_shock")
    @patch("plant_monitoring.flagger.check_draft")
    @patch("plant_monitoring.flagger.get_average_sensor_reading")
    def test_check_immediate_conditions(
        self,
        mock_get_average_sensor_reading: MagicMock,
        mock_check_draft: MagicMock,
        mock_check_humidity_shock: MagicMock,
        mock_check_shock_events: MagicMock,
        mock_get_current_readings: MagicMock,
    ) -> None:
        # Mock current readings
        mock_get_current_readings.return_value = {"soil_moisture": 50}
        mock_get_average_sensor_reading.return_value = 30
        # Mock other checks
        mock_check_shock_events.return_value = True
        mock_check_humidity_shock.return_value = FlagList({"flag": ["hs"]})
        mock_check_draft.return_value = FlagList({"flag": ["dr"]})

        # Call the function
        result = check_immediate_conditions(self.db, self.plant_id)

        # Verify the flags
        expected_flags = FlagList({"flag": ["wat", "mv", "hs", "dr"]})
        self.assertEqual(result, expected_flags)

    @patch("plant_monitoring.flagger.get_sensor_data")
    @patch("plant_monitoring.flagger.check_soil_moisture")
    @patch("plant_monitoring.flagger.check_temperature")
    @patch("plant_monitoring.flagger.check_humidity")
    @patch("plant_monitoring.flagger.check_light_levels")
    def test_check_environmental_status(
        self,
        mock_check_light_levels: MagicMock,
        mock_check_humidity: MagicMock,
        mock_check_temperature: MagicMock,
        mock_check_soil_moisture: MagicMock,
        mock_get_sensor_data: MagicMock,
    ) -> None:
        # Mock sensor data
        mock_sensor_data = {
            "timestamp": datetime.now(),
            "temperature": 22,
            "humidity": 40,
            "soil_moisture": 30,
            "light": 300,
            "shock": 0,
            "light_red": 0,
            "light_green": 0,
            "light_blue": 0,
            "light_clear": 0,
            "color_temperature": None,
        }
        mock_get_sensor_data.return_value = mock_sensor_data
        # Mock checks
        mock_check_soil_moisture.return_value = {"flag": ["sm"]}
        mock_check_temperature.return_value = {"flag": ["tm"]}
        mock_check_humidity.return_value = {"flag": ["hm"]}
        mock_check_light_levels.return_value = {"flag": ["lt"]}

        # Call the function
        result = check_environmental_status(
            self.db, self.plant_id, self.last_watered, self.recent_flags
        )

        # Verify the flags
        expected_flags = FlagList({"flag": ["sm", "tm", "hm", "lt"]})
        self.assertEqual(result, expected_flags)

    @patch("plant_monitoring.flagger.Database.execute_query")
    def test_check_trends(self, mock_execute_query: MagicMock) -> None:
        # Mock database query result
        mock_execute_query.return_value = [
            {
                "sensor_type": "temperature",
                "avg_value": 22,
                "std_dev": 1.5,
                "min_value": 20,
                "max_value": 24,
                "reading_count": 60,
            }
        ]

        # Call the function
        result: FlagList | None = check_trends(self.db, self.plant_id)

        # Verify that no flags are returned
        self.assertIsNone(obj=result)


class TestPlantManager(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = PlantSystemManager()
        self.mock_plant_system = MagicMock(spec=PlantMonitoringSystem)
        self.mock_plant_system.agent_id = 1

    def tearDown(self) -> None:
        # Ensure all threads are stopped
        self.manager.stop_all_systems()

    def test_add_plant_system(self) -> None:
        self.manager.add_plant_system(self.mock_plant_system)
        self.assertIn(1, self.manager.plant_systems)
        self.assertEqual(self.manager.plant_systems[1], self.mock_plant_system)

    def test_get_plant_system(self) -> None:
        self.manager.add_plant_system(self.mock_plant_system)
        plant_system = self.manager.get_plant_system(1)
        self.assertEqual(plant_system, self.mock_plant_system)

    def test_get_plant_system_not_found(self) -> None:
        with self.assertRaises(ValueError):
            self.manager.get_plant_system(999)

    def test_start_system(self) -> None:
        # Configure mock to actually run for a bit when run() is called
        def mock_run() -> None:
            time.sleep(0.2)  # Sleep to simulate running
            while getattr(self.mock_plant_system, 'running', True):
                time.sleep(0.1)
                
        self.mock_plant_system.run.side_effect = mock_run
        
        # Add and start system
        self.manager.add_plant_system(self.mock_plant_system)
        self.manager.start_system(1)
        
        # Verify thread is running
        self.assertIn(1, self.manager.threads)
        thread = self.manager.threads[1]
        self.assertTrue(thread.is_alive())
        
        # Clean up
        self.mock_plant_system.running = False
        thread.join(timeout=1.0)

    def test_stop_system(self) -> None:
        # Similar setup as start_system test
        def mock_run() -> None:
            time.sleep(0.2)
            while getattr(self.mock_plant_system, 'running', True):
                time.sleep(0.1)
                
        self.mock_plant_system.run.side_effect = mock_run
        
        # Add and start system
        self.manager.add_plant_system(plant_system=self.mock_plant_system)
        self.manager.start_system(agent_id=1)
        
        # Verify system started
        self.assertTrue(expr=self.manager.threads[1].is_alive())
        
        # Stop system
        self.manager.stop_system(agent_id=1)
        
        # Verify system stopped
        self.assertNotIn(member=1, container=self.manager.threads)
        self.assertFalse(expr=self.mock_plant_system.running)

    def test_start_all_systems(self) -> None:

        def mock_run() -> None:
            time.sleep(0.2)  
            while getattr(self.mock_plant_system, 'running', True):
                time.sleep(0.1)
                
        self.mock_plant_system.run.side_effect = mock_run
        
        mock_system2 = MagicMock(spec=PlantMonitoringSystem)
        mock_system2.agent_id = 2
        mock_system2.run.side_effect = mock_run

        # Add and start systems
        self.manager.add_plant_system(plant_system=self.mock_plant_system)
        self.manager.add_plant_system(plant_system=mock_system2)
        self.manager.start_all_systems()
    
        # Verify threads are running
        self.assertEqual(len(self.manager.threads), 2)
        self.assertTrue(self.manager.threads[1].is_alive())
        self.assertTrue(self.manager.threads[2].is_alive())
    
    def test_stop_all_systems(self) -> None:
        def mock_run() -> None:
            time.sleep(0.2)  
            while getattr(self.mock_plant_system, 'running', True):
                time.sleep(0.1)
                    
        self.mock_plant_system.run.side_effect = mock_run
            
        mock_system2 = MagicMock(spec=PlantMonitoringSystem)
        mock_system2.agent_id = 2
        mock_system2.run.side_effect = mock_run

        self.manager.add_plant_system(self.mock_plant_system)
        self.manager.add_plant_system(mock_system2)
        self.manager.start_all_systems()
        self.manager.stop_all_systems()
        self.assertEqual(len(self.manager.threads), 0)
        
    def test_get_status_running(self) -> None:
        def mock_run() -> None:
            time.sleep(0.2)
            while getattr(self.mock_plant_system, 'running', True):
                time.sleep(0.1)
                
        self.mock_plant_system.run.side_effect = mock_run
        
        self.manager.add_plant_system(self.mock_plant_system)
        self.manager.start_system(1)
        
        # Verify status
        self.assertEqual(self.manager.get_status(1), "running")
        
        # Clean up
        self.mock_plant_system.running = False
        self.manager.threads[1].join(timeout=1.0)

    def test_get_status_stopped(self) -> None:
        self.manager.add_plant_system(self.mock_plant_system)
        self.assertEqual(self.manager.get_status(1), "stopped")

    def test_get_status_not_found(self) -> None:
        self.assertEqual(self.manager.get_status(999), "not found")

if __name__ == "__main__":
    unittest.main()