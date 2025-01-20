from datetime import datetime, timedelta
from queue import Queue
import pytest
from unittest.mock import Mock
from langchain_openai import ChatOpenAI

from used_types import AgentType, FlagList
from agent.agent_helpers import get_agent_capabilities

from database import ChromaManager, DatabasePool
from agent import PlantAgent, EmotionalResponse
from plant_monitoring import PlantMonitoringSystem

@pytest.fixture
def current_time() -> datetime: 
    return datetime(2024, 1, 1, 12, 0, 0)

@pytest.fixture
def monitor_setup():
    db = Mock(spec=DatabasePool)
    db.execute_query.return_value = [
        {"sensor_type": "temperature", "avg_value": 25.0},
        {"sensor_type": "humidity", "avg_value": 60.0},
        {"sensor_type": "soil_moisture", "avg_value": 45.0},
    ]
    agent = Mock(spec=PlantAgent)
    chroma = Mock(spec=ChromaManager)
    
    agent.agent_id = 1
    agent.capabilities = get_agent_capabilities(agent_type=AgentType.COMPLEX)
    agent.llm = Mock(spec=ChatOpenAI)
    agent.emotional_model = Mock(spec=EmotionalResponse)

    monitor = PlantMonitoringSystem(
        db=db, 
        plant_id=1,
        agent=agent,
        chroma_manager=chroma,
        agent_type=AgentType.COMPLEX
    )
    
    return {
        'monitor': monitor,
        'db': db, 
        'agent': agent,
        'chroma': chroma
    }

@pytest.mark.parametrize("agent_type,expected_message", [
    (AgentType.SENSOR_RAW, "Raw response"),
    (AgentType.SENSOR_PROCESSED, "Processed response"),
    (AgentType.COMPLEX, "Complex response")
])

def test_agent_type_responses(monitor_setup, agent_type, expected_message):
    monitor = monitor_setup['monitor']
    agent = monitor_setup['agent']
    agent.capabilities = get_agent_capabilities(agent_type=agent_type)
    agent.run.return_value = {"final_message": expected_message}
    
    if agent_type == AgentType.SENSOR_RAW:
        result = monitor.process_raw_agent()
    elif agent_type == AgentType.SENSOR_PROCESSED:
        result = monitor.process_basic_agent(FlagList({"flag": ["test"]}))
    else:
        result = monitor.process_complex_agent(FlagList({"flag": ["test"]}))
        
    assert result == expected_message

@pytest.mark.parametrize("chat_history_length", [5, 15, 25])
def test_chat_history_management(monitor_setup, chat_history_length):
    monitor = monitor_setup['monitor']
    monitor.max_history = 20
    
    for i in range(chat_history_length):
        monitor.chat_history.append(f"Message {i}")
        
    monitor.process_complex_agent(FlagList({"flag": ["test"]}))
    assert len(monitor.chat_history) <= monitor.max_history

def test_emotional_model_integration(monitor_setup):
    monitor = monitor_setup['monitor']
    agent = monitor_setup['agent']
    
    test_pad = {"pleasure": 0.7, "arousal": 0.3, "dominance": 0.5}
    agent.emotional_model.get_pad.return_value = test_pad
    
    result = monitor.process_complex_agent(FlagList({"flag": ["test"]}))
    assert result is not None
    agent.emotional_model.get_pad.assert_called_once()

def test_init(monitor_setup):
    monitor = monitor_setup['monitor']
    assert monitor.plant_id == 1
    assert monitor.agent.agent_id == 1 
    assert isinstance(monitor.shared_queue, Queue)
    assert len(monitor.recent_flags) == 0
    assert len(monitor.chat_history) == 0

def test_process_raw_agent(monitor_setup):
    monitor = monitor_setup['monitor'] 
    db = monitor_setup['db']
    agent = monitor_setup['agent']

    agent.capabilities = get_agent_capabilities(agent_type=AgentType.SENSOR_RAW)
    db.execute_query = Mock(return_value=[{"sensor_type": "temp", "avg_value": 25.0}])
    agent.run = Mock(return_value={"final_message": "Test response"})

    result = monitor.process_raw_agent()
    assert result == "Test response"

def test_process_basic_agent(monitor_setup):
    monitor = monitor_setup['monitor']
    agent = monitor_setup['agent']
    db = monitor_setup['db']

    agent.capabilities = get_agent_capabilities(agent_type=AgentType.SENSOR_PROCESSED)
    test_flags = FlagList({"flag": ["test"]})
    agent.run = Mock(return_value={"final_message": "Basic response"})
    
    result = monitor.process_basic_agent(flags=test_flags)
    assert result == "Basic response"

def test_process_complex_agent(monitor_setup):
    monitor = monitor_setup['monitor']
    agent = monitor_setup['agent']
    db = monitor_setup['db']
    chroma = monitor_setup['chroma']

    test_flags = FlagList({"flag": ["test"], "message": "Test message"})
    
    agent.emotional_model.get_pad.return_value = {"pleasure": 0.5, "arousal": 0.5, "dominance": 0.5}
    agent.emotional_model.get_highest_severity_pad.return_value = {"pleasure": 0.5, "arousal": 0.5, "dominance": 0.5}
    agent.run.return_value = {"final_message": "Complex response"}
    chroma.add_interaction = Mock()

    result = monitor.process_complex_agent(one_dict=test_flags)
    
    assert result == "Complex response"
    assert len(monitor.chat_history) > 0
    db.execute_query.assert_called()

def test_check_flags(monitor_setup):
    monitor = monitor_setup['monitor']
    db = monitor_setup['db']
    
    current_time = datetime(2024, 1, 1, 12, 0, 0)
    
    sensor_readings = [
        {"sensor_type": "moisture", "avg_value": 50.0},
        {"sensor_type": "temperature", "avg_value": 25.0}, 
        {"sensor_type": "humidity", "avg_value": 60.0}
    ]

    db.execute_query.side_effect = lambda query, params=None: {
        "SELECT s.sensor_type": sensor_readings,
        "SELECT condition": [{"condition": "alert"}],
        "SELECT status": [{"status": "needs_water"}], 
        "SELECT trend": [{"trend": "rising"}]
    }.get(query[:20], [])

    def test_helper(method_name: str, expected_flag: list[str]) -> None:
        while not monitor.shared_queue.empty():
            monitor.shared_queue.get()
        
        method = getattr(monitor, f"_{method_name}")
        method(current_time)
        
        assert not monitor.shared_queue.empty()
        flag: FlagList = monitor.shared_queue.get()
        assert "flag" in flag
        assert flag.get("flag") == expected_flag

    monitor.capabilities.agent_type = AgentType.SENSOR_RAW
    monitor.environmental_status = current_time - timedelta(minutes=6)
    test_helper("check_sensor_raw", ["run"])
    assert monitor.nothing_for_thirty == current_time

    monitor.check_immediate = current_time - timedelta(seconds=11)
    test_helper("check_immediate_conditions", ["alert"])
    assert monitor.check_immediate == current_time
    assert monitor.nothing_for_thirty == current_time

def test_flag_cleanup(monitor_setup):
    monitor = monitor_setup['monitor']
    current_time = datetime.now()
    old_time = current_time - timedelta(hours=2)
    recent_time = current_time - timedelta(minutes=30)
    test_flags = FlagList({"flag": ["test"]})
    
    monitor.recent_flags = [
        (test_flags, old_time),
        (test_flags, recent_time)
    ]
    
    monitor._cleanup_old_flags(current_time)
    assert len(monitor.recent_flags) == 1
    assert monitor.recent_flags[0][0] == test_flags
    assert monitor.recent_flags[0][1] == recent_time

def test_invalid_flags(monitor_setup):
    monitor = monitor_setup['monitor']
    invalid_flags = FlagList({"flag": ["format"]})
    with pytest.raises(ValueError):
        monitor.process_basic_agent(invalid_flags)

def test_queue_operations(monitor_setup):
    monitor = monitor_setup['monitor']
    test_flags = FlagList({"flag": ["test"]})
    monitor._add_flags(test_flags, datetime.now())
    assert monitor.shared_queue.qsize() == 1

def test_process_messages_shutdown(monitor_setup):
    monitor = monitor_setup['monitor']
    monitor.running = False
    result = monitor.process_messages()
    assert result is None

def test_environmental_checks(monitor_setup):
    monitor = monitor_setup['monitor']
    current_time = datetime.now()
    
    monitor.environmental_status = current_time - timedelta(minutes=6)
    monitor._check_environmental_status(current_time)
    assert monitor.environmental_status == current_time

def test_trend_checks(monitor_setup): 
    monitor = monitor_setup['monitor']
    current_time = datetime.now()
    
    monitor.last_trend_check = current_time - timedelta(hours=2)
    monitor._check_trends(current_time)
    assert monitor.nothing_for_thirty == current_time
    assert monitor.last_trend_check == current_time

def test_inactivity_check(monitor_setup):
    monitor = monitor_setup['monitor']
    current_time = datetime.now()
    
    monitor.nothing_for_thirty = current_time - timedelta(minutes=31)
    monitor._check_inactivity(current_time)
    assert not monitor.shared_queue.empty()

def test_timestamp_management(monitor_setup, current_time):
    monitor = monitor_setup['monitor']
    
    monitor.environmental_status = current_time - timedelta(minutes=10)
    monitor.check_immediate = current_time - timedelta(minutes=5)
    monitor.nothing_for_thirty = current_time - timedelta(minutes=25)
    
    monitor.check_flags()
    
    assert monitor.environmental_status <= current_time
    assert monitor.check_immediate <= current_time
    assert monitor.nothing_for_thirty <= current_time

@pytest.mark.parametrize("sensor_data", [
    [{"sensor_type": "moisture", "avg_value": 20.0}],
    [{"sensor_type": "temperature", "avg_value": 25.0}],
    [{"sensor_type": "humidity", "avg_value": 60.0}]
])
def test_sensor_processing(monitor_setup, sensor_data):
    monitor = monitor_setup['monitor']
    db = monitor_setup['db']
    
    db.execute_query = Mock(return_value=sensor_data)
    result = monitor.process_raw_agent()
    assert result is not None

def test_chroma_integration(monitor_setup):
    monitor = monitor_setup['monitor']
    chroma = monitor_setup['chroma']
    
    test_flags = FlagList({"flag": ["test"], "message": "Test interaction"})
    monitor.process_complex_agent(test_flags)
    
    chroma.add_interaction.assert_called()