import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta
from database import Database
from used_types import FlagList
from plant_monitoring import Flagger
from plant_monitoring.plant_monitoring_helpers import (
    check_temperature,
    check_color_temperature,
    check_rgb_balance,
    check_compound_conditions,
    check_humidity_shock,
    check_draft,
    check_humidity,
    check_soil_moisture,
    check_light_levels,
    calculate_vpd,
    process_flags,
    Cache
)

# Fixtures
@pytest.fixture
def mock_db():
    return MagicMock(spec=Database)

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
def flagger_instance(mock_db):
    with patch('plant_monitoring.flagger.open') as mock_open:
        mock_open.return_value.__enter__.return_value.read.return_value = '''
        {
            "min_temp": 18,
            "max_temp": 28,
            "humidity_min": 40,
            "humidity_max": 80,
            "soil_moisture_min": 20,
            "soil_moisture_max": 80
        }
        '''
        return Flagger(mock_db, plant_id=1)

# Helper Function Tests
def test_check_temperature(optimal_stats):
    # Test low temperature
    assert check_temperature(15, optimal_stats) == FlagList(["tl"])
    # Test high temperature
    assert check_temperature(30, optimal_stats) == FlagList(["th"])
    # Test optimal temperature
    assert check_temperature(22, optimal_stats) == FlagList([])
    # Test None temperature
    assert check_temperature(None, optimal_stats) == FlagList([])
    # Test boundary conditions
    assert check_temperature(18, optimal_stats) == FlagList([])
    assert check_temperature(28, optimal_stats) == FlagList([])

def test_check_color_temperature():
    # Test low color temperature
    reading = {"sensor_type": "colour_temperature", "value": 2000}
    assert check_color_temperature(reading) == FlagList(["ct_low"])
    
    # Test high color temperature
    reading = {"sensor_type": "colour_temperature", "value": 7000}
    assert check_color_temperature(reading) == FlagList(["ct_high"])
    
    # Test optimal color temperature
    reading = {"sensor_type": "colour_temperature", "value": 4000}
    assert check_color_temperature(reading) == FlagList([])
    
    # Test missing reading
    assert check_color_temperature({}) == FlagList()

def test_check_rgb_balance():
    # Test red heavy
    readings = [
        {"sensor_type": "light_red", "value": 100},
        {"sensor_type": "light_green", "value": 20},
        {"sensor_type": "light_blue", "value": 20},
        {"sensor_type": "light_clear", "value": 200},
    ]
    assert check_rgb_balance(readings) == FlagList(["red_heavy"])

    # Test blue heavy
    readings = [
        {"sensor_type": "light_red", "value": 20},
        {"sensor_type": "light_green", "value": 20}, 
        {"sensor_type": "light_blue", "value": 100},
        {"sensor_type": "light_clear", "value": 200},
    ]
    assert check_rgb_balance(readings) == FlagList(["blue_heavy"])

    # Test green heavy
    readings = [
        {"sensor_type": "light_red", "value": 20},
        {"sensor_type": "light_green", "value": 100}, 
        {"sensor_type": "light_blue", "value": 20},
        {"sensor_type": "light_clear", "value": 200},
    ]
    assert check_rgb_balance(readings) == FlagList(["green_heavy"])

    # Test poor light quality
    readings = [
        {"sensor_type": "light_red", "value": 5},
        {"sensor_type": "light_green", "value": 5}, 
        {"sensor_type": "light_blue", "value": 5},
        {"sensor_type": "light_clear", "value": 200},
    ]
    assert check_rgb_balance(readings) == FlagList(["poor_light_qual"])

    # Test balanced light
    readings = [
        {"sensor_type": "light_red", "value": 30},
        {"sensor_type": "light_green", "value": 30}, 
        {"sensor_type": "light_blue", "value": 30},
        {"sensor_type": "light_clear", "value": 100},
    ]
    assert check_rgb_balance(readings) == FlagList([])

@patch('plant_monitoring.plant_monitoring_helpers.flagger_helper.get_time_of_day')
def test_check_light_levels(mock_time):
    # Test morning conditions
    mock_time.return_value = "morning"
    assert check_light_levels(2) == FlagList(["ll"])
    assert check_light_levels(20) == FlagList(["lml"]) 
    assert check_light_levels(100) == FlagList(["lmh"])
    assert check_light_levels(600) == FlagList(["vhl"])

    # Test night conditions
    mock_time.return_value = "night"
    assert check_light_levels(600) == FlagList(["nlh"])
    assert check_light_levels(100) == FlagList([])
    
    # Test missing reading
    assert check_light_levels(None) == FlagList([])

def test_check_humidity_shock():
    # Test significant humidity increase
    assert check_humidity_shock(60.0, 80.0) == FlagList(["hs"])
    # Test significant humidity decrease  
    assert check_humidity_shock(60.0, 40.0) == FlagList(["hd"])
    # Test within normal range
    assert check_humidity_shock(60.0, 65.0) == FlagList([])
    # Test edge cases
    assert check_humidity_shock(60.0, 75.0) == FlagList([])  # Just below threshold
    assert check_humidity_shock(60.0, 76.0) == FlagList(["hs"])  # Just above threshold
    # Test with missing readings
    assert check_humidity_shock(None, 60.0) == FlagList([])
    assert check_humidity_shock(60.0, None) == FlagList([])
    assert check_humidity_shock(None, None) == FlagList([])

def test_check_draft():
    # Test significant changes
    assert check_draft(25.0, 20.0, 60.0, 40.0) == FlagList(["dr"])
    # Test within normal range
    assert check_draft(20.0, 19.5, 45.0, 42.0) == FlagList([])
    # Test edge cases
    assert check_draft(22.0, 20.0, 50.0, 44.0) == FlagList(["dr"])  # Exactly at threshold
    assert check_draft(22.0, 20.1, 50.0, 45.1) == FlagList([])  # Just below threshold
    # Test with missing readings
    assert check_draft(None, 20.0, 60.0, 40.0) == FlagList([])
    assert check_draft(25.0, None, 60.0, 40.0) == FlagList([])
    assert check_draft(25.0, 20.0, None, 40.0) == FlagList([])
    assert check_draft(25.0, 20.0, 60.0, None) == FlagList([])

def test_check_humidity(optimal_stats):
    # Test low humidity
    assert check_humidity(30, optimal_stats) == FlagList(["hl"])
    # Test high humidity
    assert check_humidity(85, optimal_stats) == FlagList(["hh"])
    # Test optimal humidity
    assert check_humidity(60, optimal_stats) == FlagList([])
    # Test boundary conditions
    assert check_humidity(40, optimal_stats) == FlagList([])
    assert check_humidity(80, optimal_stats) == FlagList([])
    # Test missing reading
    assert check_humidity(None, optimal_stats) == FlagList([])

def test_check_soil_moisture(optimal_stats):
    recent_flags = []
    current_time = datetime.now()
    
    # Test low moisture
    flags = check_soil_moisture(
        moisture=10,
        recent_flags=recent_flags,
        watered_time=current_time - timedelta(hours=2),
        optimal_stats=optimal_stats,
    )
    assert "wl" in flags.flags

    # Test high moisture right after watering
    flags = check_soil_moisture(
        moisture=85,
        recent_flags=recent_flags,
        watered_time=current_time,
        optimal_stats=optimal_stats,
    )
    assert "wh" in flags.flags

    # Test watering detection after low moisture
    recent_flags = [(FlagList(["wl"]), current_time - timedelta(minutes=30))]
    flags = check_soil_moisture(
        moisture=85,
        recent_flags=recent_flags,
        watered_time=current_time - timedelta(hours=2),
        optimal_stats=optimal_stats,
    )
    assert "wh" in flags.flags  # Should get high moisture flag since it's above max

    # Test optimal moisture
    flags = check_soil_moisture(
        moisture=50,
        recent_flags=recent_flags,
        watered_time=current_time - timedelta(hours=2),
        optimal_stats=optimal_stats,
    )
    assert len(flags.flags) == 0

    # Test missing moisture reading
    flags = check_soil_moisture(
        moisture=None,
        recent_flags=recent_flags,
        watered_time=current_time,
        optimal_stats=optimal_stats,
    )
    assert len(flags.flags) == 0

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

    # Test optimal conditions
    flags = check_compound_conditions(22, 60, 50)
    assert len(flags.flags) == 0

    # Test missing readings
    flags = check_compound_conditions(None, None, None)
    assert len(flags.flags) == 0
    flags = check_compound_conditions(None, 60, None)
    assert len(flags.flags) == 0

def test_calculate_vpd():
    # Test low VPD conditions
    vpd_low = calculate_vpd(20, 90)
    assert 0 <= vpd_low < 0.5

    # Test high VPD conditions
    vpd_high = calculate_vpd(30, 30)
    assert vpd_high > 2.0

    # Test optimal VPD conditions
    vpd_optimal = calculate_vpd(24, 60)
    assert 0.8 <= vpd_optimal <= 1.5

# Flagger Class Tests
def test_flagger_initialization(flagger_instance):
    assert flagger_instance.plant_id == 1
    assert isinstance(flagger_instance.actual_data_cache, Cache)
    assert isinstance(flagger_instance.immediate_cache, Cache)
    assert isinstance(flagger_instance.average_cache, Cache)
    assert isinstance(flagger_instance.OPTIMAL_STATS, dict)

def test_get_cached_sensor_data(flagger_instance):
    # Test cache miss
    mock_data = [
        {"sensor_type": "temperature", "value": 25.0},
        {"sensor_type": "humidity", "value": 60.0}
    ]
    flagger_instance.db.execute_query.return_value = mock_data
    
    cache = Cache(timedelta(minutes=1))
    result = flagger_instance.get_cached_sensor_data(cache)
    assert result is not None
    assert result["temperature"] == 25.0
    assert result["humidity"] == 60.0
    
    # Test cache hit
    expected_data = {"temperature": 25.0, "humidity": 60.0}
    cache.set_sensor_data(1, expected_data)
    result = flagger_instance.get_cached_sensor_data(cache)
    assert result == expected_data

def test_check_immediate_conditions(flagger_instance):
    # Test normal conditions
    flagger_instance.get_cached_sensor_data = MagicMock(return_value={
        "soil_moisture": 70,
        "humidity": 60,
        "temperature": 25,
        "shock": 0
    })
    
    flagger_instance.average_cached_sensor_data = MagicMock(return_value={
        "soil_moisture": 50,
        "humidity": 40,
        "temperature": 22
    })

    flags = flagger_instance.check_immediate_conditions()
    assert "wat" in flags.flags
    assert "hs" in flags.flags
    assert "dr" in flags.flags

    # Test missing readings
    flagger_instance.get_cached_sensor_data = MagicMock(return_value=None)
    flags = flagger_instance.check_immediate_conditions()
    assert len(flags.flags) == 0

def test_check_environmental_status(flagger_instance):
    # Test various environmental conditions
    flagger_instance.get_cached_sensor_data = MagicMock(return_value={
        "soil_moisture": 10,
        "temperature": 34,
        "humidity": 85,
        "light": 600
    })
    
    flags = flagger_instance.check_environmental_status()
    assert "wl" in flags.flags
    assert "th" in flags.flags
    assert "hh" in flags.flags
    assert "vhl" in flags.flags
    assert "fungal_risk" in flags.flags

    # Test optimal conditions
    flagger_instance.get_cached_sensor_data = MagicMock(return_value={
        "soil_moisture": 50,
        "temperature": 22,
        "humidity": 60,
        "light": 100
    })
    
    flags = flagger_instance.check_environmental_status()
    assert len(flags.flags) == 1  # Only lmh flag for medium-high light
    assert "lmh" in flags.flags

@patch('plant_monitoring.flagger.get_time_of_day')
def test_check_trends(mock_time, flagger_instance):
    mock_time.return_value = "day"
    
    # Test various trend conditions
    flagger_instance.db.execute_query.return_value = [
        {
            "sensor_type": "temperature",
            "avg_value": 25.0,
            "std_dev": 2.0,
            "min_value": 20.0,
            "max_value": 30.0,
            "reading_count": 12
        },
        {
            "sensor_type": "humidity",
            "avg_value": 60.0,
            "std_dev": 3.0,
            "min_value": 50.0,
            "max_value": 70.0,
            "reading_count": 15
        },
        {
            "sensor_type": "soil_moisture",
            "avg_value": 50.0,
            "std_dev": 0.3,
            "min_value": 49.0,
            "max_value": 51.0,
            "reading_count": 20
        },
        {
            "sensor_type": "light",
            "avg_value": 100.0,
            "std_dev": 50.0,
            "min_value": 50.0,
            "max_value": 150.0,
            "reading_count": 10
        }
    ]
    
    flags = flagger_instance.check_trends()
    assert "temp_unstable" in flags.flags
    assert "dr" in flags.flags
    assert "moisture_stagnant" in flags.flags
    assert "light_unstable" in flags.flags

    # Test no trends
    flagger_instance.db.execute_query.return_value = [
        {
            "sensor_type": "temperature",
            "avg_value": 25.0,
            "std_dev": 1.0,
            "min_value": 24.0,
            "max_value": 26.0,
            "reading_count": 12
        }
    ]
    
    flags = flagger_instance.check_trends()
    assert len(flags.flags) == 0
