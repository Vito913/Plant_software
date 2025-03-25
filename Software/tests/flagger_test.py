import logging
from unittest.mock import MagicMock, patch

import pytest

from src.database import Database
from src.helpers import calculate_vpd, check_compound_conditions, check_draft, check_humidity, check_humidity_shock, check_light_levels
from src.plant_monitoring import Flagger
from src.used_types import FlagList

logger = logging.getLogger(__name__)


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
    with patch("src.plant_monitoring.flagger.open") as mock_open:
        mock_open.return_value.__enter__.return_value.read.return_value = """
        {
            "min_temp": 18,
            "max_temp": 28,
            "humidity_min": 40,
            "humidity_max": 80,
            "soil_moisture_min": 20,
            "soil_moisture_max": 80
        }
        """
        return Flagger(mock_db, plant_id=1, verbose=False)


@patch("src.helpers.flagger_helper.get_time_of_day")
def test_check_light_levels(mock_time):
    # Test daytime conditions
    mock_time.return_value = "morning"
    assert check_light_levels(2) == FlagList(["ll"])
    assert check_light_levels(100) == FlagList([])
    assert check_light_levels(160) == FlagList(["lmh"])
    assert check_light_levels(501) == FlagList(["vhl"])

    # Test night conditions
    mock_time.return_value = "night"
    assert check_light_levels(150) == FlagList(["nlh"])
    assert check_light_levels(50) == FlagList([])


def test_check_humidity_shock():
    # Test significant humidity increase
    assert check_humidity_shock(60.0, 80.0, logger=logger) == FlagList(["hs"])
    # Test significant humidity decrease
    assert check_humidity_shock(60.0, 40.0, logger=logger) == FlagList(["hd"])
    # Test within normal range
    assert check_humidity_shock(60.0, 65.0, logger=logger) == FlagList([])
    # Test edge cases
    assert check_humidity_shock(60.0, 75.0, logger=logger) == FlagList([])  # Just below threshold
    assert check_humidity_shock(60.0, 76.0, logger=logger) == FlagList(["hs"])  # Just above threshold


def test_check_draft():
    # Test draft detected - both temperature and humidity changes exceed thresholds
    assert check_draft(25.0, 22.0, 65.0, 55.0, logger=logger) == FlagList(["dr"])
    assert check_draft(22.0, 25.0, 55.0, 65.0, logger=logger) == FlagList(["dr"])

    # Test no draft - only temperature change exceeds threshold
    assert check_draft(25.0, 22.0, 62.0, 60.0, logger=logger) == FlagList()

    # Test no draft - only humidity change exceeds threshold
    assert check_draft(23.0, 22.0, 65.0, 55.0, logger=logger) == FlagList()

    # Test no draft - both changes below thresholds
    assert check_draft(23.0, 22.0, 62.0, 60.0, logger=logger) == FlagList()

    # Test edge cases - exactly at threshold
    # temp change = 2, humidity change = 5
    assert check_draft(24.0, 22.0, 65.0, 60.0, logger=logger) == FlagList()
    # just above thresholds
    assert check_draft(24.1, 22.0, 65.1, 60.0, logger=logger) == FlagList(["dr"])
    # Test with negative changes (absolute value should be used)
    assert check_draft(20.0, 23.0, 50.0, 60.0, logger=logger) == FlagList(["dr"])


def test_check_humidity(optimal_stats):
    # Test low humidity
    assert check_humidity(30, optimal_stats, logger=logger) == FlagList(["hl"])
    # Test high humidity
    assert check_humidity(85, optimal_stats, logger=logger) == FlagList(["hh"])
    # Test optimal humidity
    assert check_humidity(60, optimal_stats, logger=logger) == FlagList([])
    # Test boundary conditions
    assert check_humidity(40, optimal_stats, logger=logger) == FlagList([])
    assert check_humidity(80, optimal_stats, logger=logger) == FlagList([])


def test_check_compound_conditions():
    # Test fungal risk conditions

    # Test overwatering risk
    flags = check_compound_conditions(25, 85, 85, logger=logger)
    assert "or" in flags.flags
    assert "fr" in flags.flags

    # Test optimal conditions
    flags = check_compound_conditions(22, 60, 50, logger=logger)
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


@patch("src.plant_monitoring.flagger.get_current_readings")
@patch("src.plant_monitoring.flagger.get_full_average_reading")
def test_check_immediate_conditions(mock_avg_readings, mock_current_readings, flagger_instance):
    # Test conditions that should trigger flags
    mock_current_readings.return_value = {
        "soil_moisture": 70,
        "humidity": 60,
        "temperature": 25,
        "shock": 0,
    }

    mock_avg_readings.return_value = {"soil_moisture": 50, "humidity": 40, "temperature": 22}

    flags = flagger_instance.check_immediate_conditions()
    assert "hs" in flags.flags
    assert "dr" in flags.flags

    # Test shock detection
    mock_current_readings.return_value = {
        "soil_moisture": 50,
        "humidity": 50,
        "temperature": 22,
        "shock": 1,
    }

    mock_avg_readings.return_value = {"soil_moisture": 50, "humidity": 50, "temperature": 22}

    flags = flagger_instance.check_immediate_conditions()
    assert "mv" in flags.flags

    # Test missing readings
    mock_current_readings.return_value = None
    mock_avg_readings.return_value = None
    flags = flagger_instance.check_immediate_conditions()
    assert len(flags.flags) == 0


@patch("src.plant_monitoring.flagger.get_current_readings")
@patch("src.plant_monitoring.flagger.get_average_sensor_reading")
@patch("src.helpers.flagger_helper.get_time_of_day")  # Patch at the module level where it's used
def test_check_environmental_status(mock_time, mock_avg_soil, mock_current_readings, flagger_instance):
    # Set the return value for get_time_of_day
    mock_time.return_value = "morning"

    # Test various environmental conditions
    mock_current_readings.return_value = {
        "temperature": 34,
        "humidity": 85,
        "light": 600,
    }
    mock_avg_soil.return_value = 10

    flags = flagger_instance.check_environmental_status()
    assert "wl" in flags.flags
    assert "th" in flags.flags
    assert "hh" in flags.flags
    assert "lvpd" in flags.flags

    # Test optimal conditions
    mock_current_readings.return_value = {
        "temperature": 22,
        "humidity": 60,
        "light": 160,  # Changed from 200 to 160 to match the threshold in test_check_light_levels
    }
    mock_avg_soil.return_value = 50

    flags = flagger_instance.check_environmental_status()
    assert len(flags.flags) == 1
    assert "lmh" in flags.flags


@patch("src.plant_monitoring.flagger.get_trend_data")
def test_check_trends(mock_trend_data, flagger_instance):
    # Test trend conditions with temperature fluctuations
    mock_trend_data.return_value = [
        {
            "sensor_type": "temperature",
            "std_dev": 2.0,
        },
    ]

    flags = flagger_instance.check_trends()
    assert "tu" in flags.flags  # Temperature unstable flag

    # Test no trends/normal conditions
    mock_trend_data.return_value = [
        {
            "sensor_type": "temperature",
            "std_dev": 1.0,
        },
    ]

    flags = flagger_instance.check_trends()
    assert len(flags.flags) == 0

    # Test no data
    mock_trend_data.return_value = None
    flags = flagger_instance.check_trends()
    assert len(flags.flags) == 0
