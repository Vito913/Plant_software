import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from agent.agent import PlantAgent, get_agent_capabilities, create_agent, AgentType
from agent.types import AgentConfig
from database.database import Database
from agent.agent_tools import ToolManager
from unittest.mock import create_autospec

@pytest.fixture
def mock_llm():
    llm = MagicMock(spec=ChatOpenAI)
    llm.invoke.return_value = MagicMock(content="Test response")
    return llm

@pytest.fixture 
def mock_database():
    return MagicMock(spec=Database)

@pytest.fixture
def tool_manager(mock_database):
    tm = ToolManager()
    tm.database = mock_database
    return tm

@pytest.fixture
def basic_agent(mock_llm):
    capabilities = get_agent_capabilities(AgentType.SENSOR_RAW)
    return PlantAgent(
        plant_type="test_plant",
        llm=mock_llm,
        plant_id=1,
        capabilities=capabilities,
        tools=[],
        emotional_model=None
    )

def test_agent_initialization(basic_agent):
    assert basic_agent.plant_type == "test_plant"
    assert basic_agent.plant_id == 1
    assert basic_agent.call_count == 0

def test_get_agent_capabilities():
    capabilities = get_agent_capabilities(AgentType.SENSOR_RAW)
    assert capabilities.input_type == "raw"
    assert not capabilities.pad_values
    assert not capabilities.pad_text
    assert not capabilities.memory_enabled

def test_create_basic_agent(mock_llm):
    config = AgentConfig(
        plant_id=1,
        plant_type="test_plant",
        llm=mock_llm,
        capabilities=get_agent_capabilities(AgentType.SENSOR_RAW),
        emotional_model=None,
        tools=[]
    )
    agent = create_agent(config)
    assert isinstance(agent, PlantAgent)

def test_tool_manager_initialization(tool_manager):
    assert tool_manager.database is not None
    assert not tool_manager.emotional_model
    assert tool_manager.llm is None


def test_sensor_data_tool(tool_manager, mock_database):
    mock_database = create_autospec(Database)
    mock_database.execute_query.return_value = 75.5
    result = tool_manager.get_sensor_data()
    
    assert isinstance(result, dict)
    assert all(key in result for key in ['light', 'humidity', 'temperature', 'soil_moisture'])

def test_get_time_tool(tool_manager):
    time = tool_manager.get_time_tool()
    assert isinstance(time, str)
    assert ":" in time

def test_agent_run(basic_agent):
    messages = [
        SystemMessage(content="You are a test plant"),
        HumanMessage(content="How are you?")
    ]
    result = basic_agent.run(messages)
    assert "final_message" in result

def test_invalid_agent_creation(mock_llm):
    with pytest.raises(ValueError):
        config = AgentConfig(
            plant_id=1,
            plant_type="test_plant",
            llm=mock_llm,
            capabilities=get_agent_capabilities(AgentType.PAD_BASIC),
            emotional_model=None,

        )
        create_agent(config)

def test_tool_manager_dependencies(tool_manager):
    assert tool_manager.get_basic_tools() == [
        tool_manager.get_time_tool, 
        tool_manager.get_plant_information,
        tool_manager.get_sensor_data
    ]

@patch('agent.agent_tools.get_access_token')
@patch('agent.agent_tools.search_plants')
def test_plant_information_tool(mock_search, mock_token, tool_manager, mock_llm):
    mock_token.return_value = "test_token"
    mock_search.return_value = {"results": [{"pid": "test_plant"}]}
    tool_manager.llm = mock_llm
    mock_llm.invoke.return_value.content = "test_plant"
    
    result = tool_manager.get_plant_information("test plant")
    assert mock_search.called
    assert mock_token.called