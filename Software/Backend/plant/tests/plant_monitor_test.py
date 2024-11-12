import unittest
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta
from database.database import Database
from plant_monitoring.types import SensorData, Flags
import plant_monitoring.flagger as flagger
from plant_monitoring.flagger import (
    get_sensor_data,
    get_all_flags,
    check_immediate_conditions,
    check_environmental_status,
    check_trends,
)

class TestFlagger(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock(spec=Database)
        self.plant_id = 1
        self.last_watered = datetime.now() - timedelta(days=1)
        self.recent_flags = []

    @patch('plant_monitoring.flagger.get_current_readings')
    def test_get_sensor_data_with_cache(self, mock_get_current_readings):
        # Set up cached data
        cache_time = datetime.now()
        cached_data = SensorData({
            "timestamp": cache_time,
            "temperature": 25,
            "humidity": 60,
            "soil_moisture": 25,
            "light": 1000,
            "shock": 0,
            "light_red": 20,
            "light_green": 50,
            "light_blue": 30,
            "light_clear": 20,
            "color_temperature": None,
        })

        flagger._sensor_cache[self.plant_id] = (cached_data, cache_time)

        # Call the function
        result = get_sensor_data(self.db, self.plant_id)

        # Verify that get_current_readings was not called
        mock_get_current_readings.assert_not_called()
        self.assertEqual(result, cached_data)

    @patch('plant_monitoring.flagger.get_current_readings')
    def test_get_sensor_data_without_cache(self, mock_get_current_readings):
        # Invalidate cache
        past_time = datetime.now() - timedelta(minutes=15)
        flagger._sensor_cache[self.plant_id] = (SensorData({
            'timestamp': past_time,
            'temperature': 25,
            'humidity': 50,
            'soil_moisture': 30,
            'light': 300,
            'shock': 0,
            'light_red': 0,
            'light_green': 0,
            'light_blue': 0,
            'light_clear': 0,
            'color_temperature': None,
        }), past_time)

        # Mock sensor readings
        mock_readings = {'temperature': 26}
        mock_get_current_readings.return_value = mock_readings

        # Call the function
        result = get_sensor_data(self.db, self.plant_id)

        # Verify that get_current_readings was called
        mock_get_current_readings.assert_called_once_with(self.db, self.plant_id)
        self.assertEqual(result, mock_readings)

    @patch('plant_monitoring.flagger.check_immediate_conditions')
    @patch('plant_monitoring.flagger.check_environmental_status')
    @patch('plant_monitoring.flagger.check_trends')
    def test_get_all_flags(self, mock_check_trends, mock_check_environmental_status, mock_check_immediate_conditions):
        # Mock flag functions
        mock_check_immediate_conditions.return_value = Flags({'flag': ['mv']})
        mock_check_environmental_status.return_value = Flags({'flag': ['sm']})
        mock_check_trends.return_value = Flags({'flag': ['lt']})

        # Call the function
        result = get_all_flags(self.db, self.plant_id, self.last_watered, self.recent_flags)

        # Verify the combined flags
        expected_flags = Flags({'flag': ['mv', 'sm', 'lt']})
        self.assertEqual(result, expected_flags)

    @patch('plant_monitoring.flagger.get_current_readings')
    @patch('plant_monitoring.flagger.check_shock_events')
    @patch('plant_monitoring.flagger.check_humidity_shock')
    @patch('plant_monitoring.flagger.check_draft')
    def test_check_immediate_conditions(self, mock_check_draft, mock_check_humidity_shock, mock_check_shock_events, mock_get_current_readings):
        # Mock current readings
        mock_get_current_readings.return_value = {'soil_moisture': 50}
        # Mock other checks
        mock_check_shock_events.return_value = True
        mock_check_humidity_shock.return_value = ['hs']
        mock_check_draft.return_value = True

        # Call the function
        result = check_immediate_conditions(self.db, self.plant_id)

        # Verify the flags
        expected_flags = Flags({'flag': ['wat', 'mv', 'hs', 'd']})
        self.assertEqual(result, expected_flags)

    @patch('plant_monitoring.flagger.get_sensor_data')
    @patch('plant_monitoring.flagger.check_soil_moisture')
    @patch('plant_monitoring.flagger.check_temperature')
    @patch('plant_monitoring.flagger.check_humidity')
    @patch('plant_monitoring.flagger.check_light_levels')
    def test_check_environmental_status(self, mock_check_light_levels, mock_check_humidity, mock_check_temperature, mock_check_soil_moisture, mock_get_sensor_data):
        # Mock sensor data
        mock_sensor_data = SensorData({
            'timestamp': datetime.now(),
            'temperature': 22,
            'humidity': 40,
            'soil_moisture': 30,
            'light': 300,
            'shock': 0,
            'light_red': 0,
            'light_green': 0,
            'light_blue': 0,
            'light_clear': 0,
            'color_temperature': None,
        })
        mock_get_sensor_data.return_value = mock_sensor_data
        # Mock checks
        mock_check_soil_moisture.return_value = ['sm']
        mock_check_temperature.return_value = ['tm']
        mock_check_humidity.return_value = ['hm']
        mock_check_light_levels.return_value = ['lt']

        # Call the function
        result = check_environmental_status(self.db, self.plant_id, self.last_watered, self.recent_flags)

        # Verify the flags
        expected_flags = Flags({'flag': ['sm', 'tm', 'hm', 'lt']})
        self.assertEqual(result, expected_flags)

    @patch('plant_monitoring.flagger.db.execute_query')
    def test_check_trends(self, mock_execute_query):
        # Mock database query result
        mock_execute_query.return_value = [
            {
                'sensor_type': 'temperature',
                'avg_value': 22,
                'std_dev': 1.5,
                'min_value': 20,
                'max_value': 24,
                'reading_count': 60
            }
        ]

        # Call the function
        result = check_trends(self.db, self.plant_id)

        # Verify that no flags are returned
        self.assertIsNone(result)

if __name__ == '__main__':
    unittest.main()