import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta
from database import Database
from used_types import FlagList
from plant_monitoring.flagger import Flagger
from plant_monitoring.plant_monitoring_helpers import (
    check_temperature,
    check_color_temperature,
    check_rgb_balance,
    check_light_quality,
    check_compound_conditions,
    check_humidity_shock,
    check_draft,
    check_humidity,
    check_soil_moisture,
    check_light_levels,
    calculate_vpd,
    get_messages_from_flags,
    process_flags
)

@pytest.fixture
def optimal_stats():
    return {
        "min_temp": 18,
        "max_temp": 28,
        "humidity_min": 40,
        "humidity_max": 80,
        "soil_moisture_min": 20,
        "soil_moisture_max": 80,
    }

@pytest.fixture
def mock_db():
    return MagicMock(spec=Database)

@pytest.fixture
def flagger_instance(mock_db):
    return Flagger(mock_db, plant_id=1)

def test_check_temperature(optimal_stats):
    assert check_temperature(15, optimal_stats) == FlagList(["tl"])
    assert check_temperature(30, optimal_stats) == FlagList(["th"])
    assert check_temperature(22, optimal_stats) == FlagList([])
    assert check_temperature(None, optimal_stats) == FlagList([])

def test_check_color_temperature():
    reading = {"sensor_type": "colour_temperature", "value": 2000}
    assert check_color_temperature(reading) == FlagList(["ct_low"])
    
    reading = {"sensor_type": "colour_temperature", "value": 7000}
    assert check_color_temperature(reading) == FlagList(["ct_high"])
    
    reading = {"sensor_type": "colour_temperature", "value": 4000}
    assert check_color_temperature(reading) == FlagList([])

def test_check_rgb_balance():
    readings = [
        {"sensor_type": "light_red", "value": 100},
        {"sensor_type": "light_green", "value": 20},
        {"sensor_type": "light_blue", "value": 20},
        {"sensor_type": "light_clear", "value": 200},
    ]
    assert check_rgb_balance(readings) == FlagList(["red_heavy"])

    readings = [
        {"sensor_type": "light_red", "value": 20},
        {"sensor_type": "light_green", "value": 20}, 
        {"sensor_type": "light_blue", "value": 100},
        {"sensor_type": "light_clear", "value": 200},
    ]
    assert check_rgb_balance(readings) == FlagList(["blue_heavy"])

@patch('plant_monitoring.plant_monitoring_helpers.flagger_helper.get_time_of_day')
def test_check_light_levels(mock_time):
    mock_time.return_value = "morning"
    assert check_light_levels(2) == FlagList(["ll"])
    assert check_light_levels(20) == FlagList(["lml"]) 
    assert check_light_levels(100) == FlagList(["lmh"])
    assert check_light_levels(600) == FlagList(["vhl"])

    mock_time.return_value = "night"
    assert check_light_levels(600) == FlagList(["nlh"])
    assert check_light_levels(100) == FlagList()

def test_check_humidity_shock():
    # Test significant humidity increase
    assert check_humidity_shock(60.0, 80.0) == FlagList(["hs"])

    # Test significant humidity decrease  
    assert check_humidity_shock(60.0, 40.0) == FlagList(["hd"])

    # Test within normal range
    assert check_humidity_shock(60.0, 65.0) == FlagList([])

    # Test with missing readings
    assert check_humidity_shock(None, 60.0) == FlagList([])
    assert check_humidity_shock(60.0, None) == FlagList([])
    assert check_humidity_shock(None, None) == FlagList([])

def test_check_draft():
    # Test significant changes in both temp and humidity
    assert check_draft(25.0, 20.0, 60.0, 40.0) == FlagList(["dr"])
    
    # Test changes within normal range
    assert check_draft(20.0, 19.5, 45.0, 42.0) == FlagList([])

    # Test with missing readings
    assert check_draft(None, 20.0, 60.0, 40.0) == FlagList([])
    assert check_draft(25.0, None, 60.0, 40.0) == FlagList([])
    assert check_draft(25.0, 20.0, None, 40.0) == FlagList([])
    assert check_draft(25.0, 20.0, 60.0, None) == FlagList([])

def test_process_flags():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value.content = "Test response"
    
    flags = FlagList(["th", "hh"])
    message, category = process_flags(flags, mock_llm)
    
    assert category == "system"
    assert isinstance(message, str)
    assert mock_llm.invoke.called

def test_check_humidity(optimal_stats):
    assert check_humidity(30, optimal_stats) == FlagList(["hl"])
    assert check_humidity(85, optimal_stats) == FlagList(["hh"])
    assert check_humidity(60, optimal_stats) == FlagList()
    assert check_humidity(None, optimal_stats) == FlagList()

def test_check_compound_conditions():
    # Test fungal risk conditions
    flags = check_compound_conditions(25, 81, None)
    assert "fungal_risk" in flags.flags
    
    # Test overwatering risk
    flags = check_compound_conditions(25, 85, 85)
    assert "overwatering_risk" in flags.flags
    assert "fungal_risk" in flags.flags

    # Test VPD conditions
    flags = check_compound_conditions(25, 30, None)  
    assert "high_vpd" in flags.flags

    flags = check_compound_conditions(20, 90, None)
    assert "low_vpd" in flags.flags

    # Test with missing readings
    flags = check_compound_conditions(None, None, None)
    assert len(flags.flags) == 0

def test_check_light_quality(mock_db):
    # Mock get_light_quality_readings
    mock_db.execute_query.side_effect = [
        [
            {"sensor_type": "color_temperature", "value": 7000},
            {"sensor_type": "light_red", "value": 10},
            {"sensor_type": "light_blue", "value": 60},
            {"sensor_type": "light_green", "value": 10},
            {"sensor_type": "light_clear", "value": 200},
        ],
    ]
    flags = check_light_quality(mock_db, 1)
    assert flags is not None
    assert "ct_high" in flags.flags
    assert "blue_heavy" in flags.flags

def test_check_immediate_conditions(flagger_instance, mock_db):
    # Mock sensor data
    flagger_instance.get_cached_sensor_data = MagicMock(return_value={
        "soil_moisture": 70,
        "humidity": 60,
        "temperature": 25
    })
    
    flagger_instance.average_cached_sensor_data = MagicMock(return_value={
        "soil_moisture": 50,
        "humidity": 40,
        "temperature": 22
    })

    # Test watering detection
    flags = flagger_instance.check_immediate_conditions()
    assert "wat" in flags.flags  # Moisture increased by >15

    # Test humidity shock
    flagger_instance.get_cached_sensor_data = MagicMock(return_value={
        "humidity": 80,
        "temperature": 25,
        "soil_moisture": 50,
        "shock": 0
    })
    flags = flagger_instance.check_immediate_conditions()
    assert "hs" in flags.flags



def test_check_environmental_status(flagger_instance, mock_db, optimal_stats):
    # Mock sensor data
    flagger_instance.get_cached_sensor_data = MagicMock(return_value={
        "soil_moisture": 10,
        "temperature": 34,
        "humidity": 85,
        "light": 600 # Increased to trigger very high light flag
    })
    flagger_instance.OPTIMAL_STATS = optimal_stats
    
    flags = flagger_instance.check_environmental_status()
    
    # Check individual conditions
    assert "wl" in flags.flags  # Low soil moisture
    assert "th" in flags.flags  # High temperature
    assert "hh" in flags.flags  # High humidity
    assert "nlh" in flags.flags  # Very high light ## change to day
    
    # Check compound conditions
    assert "fungal_risk" in flags.flags  # High humidity + temperature
    assert "low_vpd" in flags.flags  # High temperature + low humidity



def test_flagger_check_trends(flagger_instance, mock_db):
    # Mock sensor data for trend analysis
    mock_db.execute_query.return_value = [
        {
            "sensor_type": "temperature",
            "avg_value": 25.0,
            "std_dev": 2.0,
            "min_value": 20.0,
            "max_value": 30.0,
            "reading_count": 12,
        },
        {
            "sensor_type": "humidity",
            "avg_value": 90.0,
            "std_dev": 3.0,
            "min_value": 80.0,
            "max_value": 95.0,
            "reading_count": 15,
        },
        {
            "sensor_type": "light",
            "std_dev": 150.0,
            "min_value": 100.0,
            "max_value": 600.0,
            "avg_value": 40.0,
        },
        {
            "sensor_type": "soil_moisture",
            "avg_value": 70.0,
            "std_dev": 0.3,
            "min_value": 69.5,
            "max_value": 70.5,
            "reading_count": 20,
        },
    ]
    flags = flagger_instance.check_trends()
    assert "temp_unstable" in flags.flags
    assert "dr" in flags.flags
    assert "moisture_stagnant" in flags.flags
    assert "vpd_low" in flags.flags

def test_check_soil_moisture(optimal_stats):
    

    # Soil moisture too low
    flags = check_soil_moisture(
        moisture=10,
        recent_flags=[], 
        watered_time=datetime.now() - timedelta(hours=2),
        optimal_stats=optimal_stats,
    )
    assert flags is not None
    assert "wl" in flags.flags

    # Soil moisture too high right after watering
    flags = check_soil_moisture(
        moisture=85,
        recent_flags=[],
        watered_time=datetime.now(), 
        optimal_stats=optimal_stats,
    )
    assert flags is not None
    assert "wh" in flags.flags

def test_calculate_vpd():
    # Low VPD
    vpd_low = calculate_vpd(20, 90)
    assert 0 <= vpd_low < 0.5

    # High VPD
    vpd_high = calculate_vpd(30, 30)
    assert vpd_high > 2.0

def test_get_messages_from_flags():
    flags = FlagList(["th", "hh", "dr"])
    messages = get_messages_from_flags(flags)
    assert len(messages) == 3
    assert messages[0][0]  # "I'm too hot..."
    assert messages[1][0]  # "The weather is too humid..."
    assert messages[2][0]  # "I feel a draft."
