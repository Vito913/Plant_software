import unittest
from unittest.mock import Mock, patch
from langchain.schema.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    BaseMessage,
)
from langchain_openai import ChatOpenAI
from agent.agent import get_agent_capabilities
from agent.types import AgentConfig, AgentType, PadValues
from plant_monitoring.types import Flags
from datetime import datetime
from database.database import Database
from database.chroma_manager import ChromaManager
from agent.emotional_model import EmotionalResponse
import logging

from helpers import (
    get_access_token,
    search_plants,
    get_plant_details,
    format_interactions,
    summarize_chat,
    summarize_chat_history,
    manage_memory,
    manage_chat_history,
    get_latest_sensor_reading,
    get_average_sensor_reading,
    add_message_to_db_with_pad,
    add_simple_message_to_db,
    get_current_readings,
    get_light_quality_readings,
    check_light_levels,
    check_temperature,
    check_humidity,
    calculate_vpd,
    check_humidity_shock,
    check_draft,
    check_light_quality,
    check_compound_conditions,
    check_shock_events,
    get_time,
    get_time_of_day,
    process_flags,
    get_messages_from_flags,
    ekman_to_pad,
    # pad_to_text,
    check_rgb_balance,
    check_color_temperature,
)

logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class FlaggerCheck(unittest.TestCase):
    def setUp(self):
        self.mock_db = Mock(spec=Database)
        self.mock_llm = Mock(spec=ChatOpenAI)
        self.optimal_stats = {
            "min_temp": 18,
            "max_temp": 28,
            "humidity_min": 40,
            "humidity_max": 80,
            "soil_moisture_min": 20,
            "soil_moisture_max": 80,
        }

    ######### Check temperature #########
    def test_check_temperature(self):
        self.assertEqual(check_temperature(15, self.optimal_stats), {"flag": ["tl"]})
        self.assertEqual(check_temperature(30, self.optimal_stats), {"flag": ["th"]})
        self.assertIsNone(check_temperature(22, self.optimal_stats))

    ######### Check light conditions #########

    def test_check_light_levels(self):
        with patch("helpers.flagger_helper.get_time_of_day", return_value="morning"):
            self.assertEqual(check_light_levels(2), {"flag": ["ll"]})
            self.assertEqual(check_light_levels(20), {"flag": ["lml"]})
            self.assertEqual(check_light_levels(100), {"flag": ["lmh"]})
            self.assertEqual(check_light_levels(600), {"flag": ["hl"]})

        with patch("helpers.flagger_helper.get_time_of_day", return_value="night"):
            self.assertEqual(check_light_levels(600), {"flag": ["nlh"]})
            self.assertIsNone(check_light_levels(100))

    def test_check_rgb_balance(self):
        # Test case for red-heavy light spectrum
        readings = [
            {"sensor_type": "light_red", "value": 100},
            {"sensor_type": "light_green", "value": 20},
            {"sensor_type": "light_blue", "value": 20},
            {"sensor_type": "light_clear", "value": 200},
        ]
        result = check_rgb_balance(readings)
        self.assertEqual(result, {"flag": ["red_heavy"]})

        # Test case for blue-heavy light spectrum
        readings = [
            {"sensor_type": "light_red", "value": 20},
            {"sensor_type": "light_green", "value": 20},
            {"sensor_type": "light_blue", "value": 100},
            {"sensor_type": "light_clear", "value": 200},
        ]
        result = check_rgb_balance(readings)
        self.assertEqual(result, {"flag": ["blue_heavy"]})

        # Test case for balanced light spectrum
        readings = [
            {"sensor_type": "light_red", "value": 100},
            {"sensor_type": "light_green", "value": 100},
            {"sensor_type": "light_blue", "value": 100},
            {"sensor_type": "light_clear", "value": 300},
        ]
        result = check_rgb_balance(readings)
        self.assertIsNone(result)

    def test_check_color_temperature(self):
        # Test case for low color temperature
        reading = {"sensor_type": "colour_temperature", "value": 2000}
        result = check_color_temperature(reading)
        self.assertIsNotNone(result)
        if result:
            self.assertEqual(result["flag"], ["ct_low"])
        # Test case for high color temperature
        reading = {"sensor_type": "colour_temperature", "value": 7000}
        result = check_color_temperature(reading)
        self.assertIsNotNone(result)
        if result:
            self.assertEqual(result["flag"], ["ct_high"])
        # Test case for optimal color temperature
        reading = {"sensor_type": "colour_temperature", "value": 4000}
        result = check_color_temperature(reading)
        self.assertIsNone(result)
        # test for none value
        reading = {"sensor_type": "light_red", "value": 100}
        result = check_color_temperature(reading)
        self.assertIsNone(result)

    def test_check_light_quality(self):
        mock_readings = [
            {"sensor_type": "colour_temperature", "value": 2000},
            {"sensor_type": "light_red", "value": 100},
            {"sensor_type": "light_green", "value": 20},
            {"sensor_type": "light_blue", "value": 20},
            {"sensor_type": "light_clear", "value": 200},
        ]

        self.mock_db.execute_query.return_value = mock_readings

        result = check_light_quality(self.mock_db, 1)
        self.assertIsNotNone(result)
        if result:
            self.assertIsInstance(result["flag"], list)
            self.assertIn("ct_low", result["flag"])

    ######### Check humidity #########
    def test_check_humidity_shock(self):
        self.mock_db.execute_query.side_effect = [
            [{"value": 80.0}],  # Current reading
            [{"avg_value": 60.0}],  # Previous average
        ]

        result = check_humidity_shock(self.mock_db, 1)
        self.assertEqual(result, {"flag": ["hs"]})

        self.mock_db.execute_query.side_effect = [
            [{"value": 40.0}],
            [{"avg_value": 60.0}],
        ]
        result = check_humidity_shock(self.mock_db, 1)
        self.assertEqual(result, {"flag": ["hd"]})

    def test_check_humidity(self):
        self.assertEqual(check_humidity(30, self.optimal_stats), {"flag": ["hl"]})
        self.assertEqual(check_humidity(90, self.optimal_stats), {"flag": ["hh"]})
        self.assertIsNone(check_humidity(60, self.optimal_stats))

    def test_calculate_vpd(self):
        vpd = calculate_vpd(25, 60)
        self.assertIsInstance(vpd, float)
        self.assertTrue(0 < vpd < 3)

    ######### Check environmental changes #########
    def test_check_draft(self):
        self.mock_db.execute_query.side_effect = [
            [{"value": 25.0}],  # Current temperature
            [{"avg_value": 20.0}],  # Average temperature
            [{"value": 60.0}],  # Current humidity
            [{"avg_value": 40.0}],  # Average humidity
        ]

        result = check_draft(self.mock_db, 1)
        self.assertEqual(result, {"flag": ["dr"]})

    ######### Check more complex conditions #########

    def test_check_compound_conditions(self):
        self.mock_db.execute_query.return_value = [
            {"sensor_type": "temperature", "avg_value": 25.0},
            {"sensor_type": "humidity", "avg_value": 85.0},
            {"sensor_type": "soil_moisture", "avg_value": 85.0},
        ]

        flags = check_compound_conditions(self.mock_db, 1)
        self.assertIsNotNone(flags)
        if flags:
            self.assertTrue("fungal_risk" in flags["flag"])
            self.assertTrue("overwatering_risk" in flags["flag"])

    ######### Check shock events #########
    def test_check_shock_events(self):
        self.mock_db.execute_query.return_value = [{"shock_count": 1}]
        flags = check_shock_events(self.mock_db, 1)
        self.assertTrue(flags)

    ######### Check flags processing #########
    def test_process_flags(self):
        flags = Flags({"flag": ["th", "hh"]})
        self.mock_llm.invoke.return_value = AIMessage(content="Combined message")

        message, category = process_flags(flags, self.mock_llm)
        self.assertEqual(category, "environment")
        self.assertEqual(message, "Combined message")
        self.mock_llm.invoke.assert_called_once()

    def test_get_messages_from_flags(self):
        flags = ["th", "hh", "invalid_flag"]
        messages = get_messages_from_flags(flags)
        self.assertEqual(len(messages), 2)  # Should only return valid flags
        self.assertTrue(all(isinstance(m, tuple) and len(m) == 2 for m in messages))

    ######### Check time #########
    def test_get_time(self):
        current_time = get_time()
        self.assertIsInstance(current_time, datetime)

    def test_get_time_of_day(self):
        with patch("helpers.time_helpers.datetime") as mock_datetime:
            test_cases = [
                (8, "morning"),
                (14, "afternoon"),
                (19, "evening"),
                (23, "night"),
            ]
            for hour, expected in test_cases:
                with self.subTest(hour=hour):
                    mock_datetime.now.return_value = datetime(2024, 1, 1, hour, 0)
                    self.assertEqual(get_time_of_day(), expected)

    ######### Check Ekman to PAD conversion #########
    def test_ekman_to_pad(self):
        ekman = [
            {"label": "anger", "score": 0.004419783595949411},
            {"label": "disgust", "score": 0.0016119900392368436},
        ]
        pad = ekman_to_pad(ekman)
        self.assertIsInstance(pad, dict)
        self.assertIn("pleasure", pad)
        self.assertIn("arousal", pad)
        self.assertIn("dominance", pad)


class MemoryCheck(unittest.TestCase):
    def setUp(self):
        # Mock dependencies
        self.mock_llm = Mock(spec=ChatOpenAI)
        self.mock_chroma = Mock(spec=ChromaManager)
        self.mock_emotional_model = Mock(spec=EmotionalResponse)
        self.mock_emotional_model.get_highest_severity_pad.return_value = {
            "pleasure": 0.5,
            "arousal": 0.2,
            "dominance": -0.1,
        }

        # Get agent capabilities
        capabilities = get_agent_capabilities(AgentType.COMPLEX)

        # Create AgentConfig
        self.agent_config = AgentConfig(
            plant_id=1,
            plant_type="test_plant",
            llm=self.mock_llm,
            capabilities=capabilities,
            emotional_model=self.mock_emotional_model,
            chroma_manager=self.mock_chroma,
        )

    def test_summarize_chat(self):
        chat_history = [
            SystemMessage(content="System message"),
            HumanMessage(content="User message"),
            AIMessage(content="AI response"),
        ]

        # Mock LLM response
        self.mock_llm.invoke.return_value = AIMessage(content="Summarized chat")

        result = summarize_chat(chat_history, self.mock_llm)

        self.assertIsInstance(result, BaseMessage)
        self.mock_llm.invoke.assert_called_once()

        # Verify the prompt template contains chat history
        call_args = self.mock_llm.invoke.call_args[0][0]
        self.assertTrue(any("System message" in msg.content for msg in call_args))
        self.assertTrue(any("User message" in msg.content for msg in call_args))
        self.assertTrue(any("AI response" in msg.content for msg in call_args))

    def test_summarize_chat_history(self):
        chat_history = [
            SystemMessage(content="System message"),
            HumanMessage(content="User question"),
            AIMessage(content="AI response"),
            HumanMessage(content="Follow up"),
            AIMessage(content="Final response"),
        ]

        # Mock LLM response
        self.mock_llm.invoke.return_value = AIMessage(content="Summarized chat history")

        summary = summarize_chat_history(chat_history, self.mock_llm)

        self.assertIsInstance(summary, str)
        self.mock_llm.invoke.assert_called_once()

    @patch("helpers.memory_helper.summarize_chat_history")
    def test_manage_memory(self, mock_summarize_chat_history):
        chat_history = [
            SystemMessage(content="System message"),
            HumanMessage(content="User message 1"),
            AIMessage(content="AI response 1"),
            HumanMessage(content="User message 2"),
            AIMessage(content="AI response 2"),
            HumanMessage(content="User message 3"),
            AIMessage(content="AI response 3"),
            HumanMessage(content="User message 4"),
            AIMessage(content="AI response 4"),
        ]

        mock_summarize_chat_history.return_value = "Summarized chat history"

        # Mock methods
        self.mock_chroma.add_interaction = Mock()

        chat_history, summarized_history = manage_memory(
            chat_history=chat_history,
            chroma_manager=self.mock_chroma,
            summarized_history=None,
            emodel=self.mock_emotional_model,
            llm=self.mock_llm,
            max_recent=5,
            max_keep=3,
        )

        self.assertIsNotNone(summarized_history)
        self.assertLessEqual(len(chat_history), 3)
        self.mock_chroma.add_interaction.assert_called_once()

    def test_manage_chat_history_with_capabilities(self):
        chat_history = [
            SystemMessage(content="System message"),
            HumanMessage(content="User message 1"),
            AIMessage(content="AI response 1"),
            HumanMessage(content="User message 2"),
            AIMessage(content="AI response 2"),
        ]

        summarized_history = SystemMessage(content="Previous conversation summary")

        new_history, new_summary = manage_chat_history(
            agent_config=self.agent_config,
            chat_history=chat_history,
            summarized_history=summarized_history,
            max_history=3,
        )

        self.assertLessEqual(len(new_history), 4)
        self.assertIsInstance(new_summary, BaseMessage)
        self.assertIs(new_summary, summarized_history)

    def test_manage_chat_history_without_memory(self):
        # Modify capabilities to disable memory
        capabilities = get_agent_capabilities(AgentType.SENSOR_RAW)
        self.agent_config.capabilities = capabilities

        chat_history = [
            SystemMessage(content="System message"),
            HumanMessage(content="User message"),
            AIMessage(content="AI response"),
            HumanMessage(content="Another message"),
            AIMessage(content="Another response"),
        ]

        new_history, new_summary = manage_chat_history(
            agent_config=self.agent_config,
            chat_history=chat_history,
            summarized_history=None,
            max_history=3,
        )

        self.assertEqual(len(new_history), 3)
        self.assertIsNone(new_summary)


class DatabaseCheck(unittest.TestCase):
    def setUp(self):
        self.mock_db = Mock(spec=Database)

    ######### Check get from database #########
    def test_get_current_readings(self):
        self.mock_db.execute_query.return_value = [
            {"sensor_type": "temperature", "avg_value": 25.0},
            {"sensor_type": "humidity", "avg_value": 60.0},
            {"sensor_type": "soil_moisture", "avg_value": 45.0},
        ]

        readings = get_current_readings(self.mock_db, 1)
        self.assertIsNotNone(readings)
        self.assertIsInstance(readings, dict)
        if readings:
            self.assertEqual(readings["temperature"], 25.0)
            self.assertEqual(readings["humidity"], 60.0)
            self.assertEqual(readings["soil_moisture"], 45.0)
        self.mock_db.execute_query.assert_called_once()

    def test_database_helpers(self):
        self.mock_db.execute_query.return_value = [{"value": 25.0}]
        reading = get_latest_sensor_reading(self.mock_db, 1, "temperature")
        self.assertEqual(reading, 25.0)

        self.mock_db.execute_query.return_value = [{"avg_value": 25.0}]
        avg_reading = get_average_sensor_reading(self.mock_db, 1, "temperature")
        self.assertEqual(avg_reading, 25.0)

    def test_get_light_quality_readings(self):
        # Setup mock database return value as a list containing a dict
        mock_reading = [
            {"sensor_type": "colour_temperature", "value": 2000},
            {"sensor_type": "light_red", "value": 100},
            {"sensor_type": "light_green", "value": 20},
            {"sensor_type": "light_blue", "value": 20},
            {"sensor_type": "light_clear", "value": 200},
        ]

        self.mock_db.execute_query.return_value = mock_reading

        # Call the function
        readings = get_light_quality_readings(self.mock_db, 1)

        # Verify database was queried
        self.mock_db.execute_query.assert_called_once()

        # Verify return value structure and contents
        self.assertIsInstance(readings, list)
        self.assertEqual(len(readings), 5)
        self.assertEqual(
            readings[0], {"sensor_type": "colour_temperature", "value": 2000}
        )

    ######### Check add to database #########
    def test_add_simple_message_to_db(self):
        message = "Test message"
        add_simple_message_to_db(self.mock_db, 1, message, "human")
        self.mock_db.execute_query.assert_called_once()
        args = self.mock_db.execute_query.call_args[0]
        self.assertIn("INSERT INTO", args[0])

    def test_add_message_to_db_with_pad(self):
        pad_values = PadValues({"pleasure": 0.5, "arousal": 0.3, "dominance": 0.7})
        message = "Test message"

        add_message_to_db_with_pad(self.mock_db, 1, message, "human", pad_values)

        self.mock_db.execute_query.assert_called_once()
        args = self.mock_db.execute_query.call_args[0]
        self.assertIn("INSERT INTO", args[0])


class ToolCheck(unittest.TestCase):

    @patch("requests.post")
    def test_get_access_token(self, mock_post):
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {"access_token": "test_token"}
        token = get_access_token("client_id", "client_secret")
        self.assertEqual(token, "test_token")

    @patch("requests.get")
    def test_search_plants(self, mock_get):
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"results": []}

        result = search_plants("token", "plant")
        self.assertEqual(result, {"results": []})

    @patch("requests.get")
    def test_get_plant_details(self, mock_get):
        # Test successful plant details retrieval
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {
            "id": 1,
            "common_name": "Test Plant",
            "scientific_name": "Testus plantus",
            "watering": "frequent",
            "sunlight": ["full sun"],
            "temperature_min": 15,
            "temperature_max": 30,
        }

        result = get_plant_details("test_token", "1")
        self.assertIsInstance(result, dict)
        if result:
            self.assertEqual(result["common_name"], "Test Plant")
            self.assertEqual(result["scientific_name"], "Testus plantus")

        # Test error handling
        mock_get.return_value.status_code = 404
        result = get_plant_details("test_token", "999")
        self.assertIsNone(result)

        # Test invalid response
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.side_effect = ValueError
        result = get_plant_details("test_token", "1")
        self.assertIsNone(result)

    def test_format_interactions(self):
        interactions = [
            {
                "time": "2023-01-01",
                "emotionality": {"pleasure": 0.5, "arousal": 0.5, "dominance": 0.5},
                "summary": "test",
            }
        ]
        result = format_interactions(interactions)
        self.assertIsInstance(result, str)
  

if __name__ == "__main__":
    unittest.main()
