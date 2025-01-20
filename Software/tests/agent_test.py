from typing import Any
import pytest
from unittest.mock import MagicMock, patch, create_autospec
from langchain.schema import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from agent import PlantAgent, ToolManager
from agent.agent_helpers import create_agent
from agent.agent_helpers import get_agent_capabilities
from used_types import AgentCapabilities, AgentConfig, AgentType
from database import DatabasePool


@pytest.fixture
def mock_llm() -> MagicMock:
    llm = MagicMock(spec=ChatOpenAI)
    llm.invoke.return_value = MagicMock(content="Test response")
    return llm

@pytest.fixture 
def mock_database() -> MagicMock:
    return MagicMock(spec=DatabasePool)

@pytest.fixture
def tool_manager(mock_database: MagicMock) -> ToolManager:
    agents_capabilities: AgentCapabilities = get_agent_capabilities(agent_type=AgentType.SENSOR_RAW)
    tm = ToolManager(agents_capabilities)
    tm.database = mock_database
    return tm

@pytest.fixture
def basic_agent(mock_llm: MagicMock) -> PlantAgent:
    capabilities: AgentCapabilities = get_agent_capabilities(agent_type=AgentType.SENSOR_RAW)
    return PlantAgent(
        plant_type="test_plant",
        llm=mock_llm,
        agent_id=1,
        capabilities=capabilities,
        tools=[],
        emotional_model=None
    )

def test_agent_initialization(basic_agent: PlantAgent) -> None:
    assert basic_agent.plant_type == "test_plant"
    assert basic_agent.agent_id == 1
    assert basic_agent.call_count == 0

def test_get_agent_capabilities() -> None:
    capabilities: AgentCapabilities = get_agent_capabilities(agent_type=AgentType.SENSOR_RAW)
    assert capabilities.input_type == "raw"
    assert not capabilities.pad_values
    assert not capabilities.appraisal
    assert not capabilities.memory_enabled

def test_create_basic_agent(mock_llm: MagicMock) -> None:
    config = AgentConfig(
        agent_id=1,
        plant_type="test_plant",
        llm=mock_llm,
        capabilities=get_agent_capabilities(agent_type=AgentType.SENSOR_RAW),
        emotional_model=None,
        tools=[]
    )
    agent: PlantAgent = create_agent(config=config, agent_type=AgentType.SENSOR_RAW)
    assert isinstance(agent, PlantAgent)

def test_tool_manager_initialization(tool_manager: ToolManager) -> None:
    assert tool_manager.database is not None
    assert not tool_manager.emotional_model
    assert tool_manager.llm is None



def test_sensor_data_tool(tool_manager: ToolManager, mock_database: MagicMock) -> None:
    mock_database = create_autospec(spec=DatabasePool)
    mock_database.execute_query.return_value = 75.5
    result = tool_manager.get_sensor_data()
    
    assert isinstance(result, dict)
    assert all(key in result for key in ['light', 'humidity', 'temperature', 'soil_moisture'])

def test_get_time_tool(tool_manager: ToolManager) -> None:
    time = tool_manager.get_time_tool()
    assert isinstance(time, str)
    assert ":" in time

def test_agent_run(basic_agent: PlantAgent) -> None:
    messages = [
        SystemMessage(content="You are a test plant"),
        HumanMessage(content="How are you?")
    ]
    result: dict[str, Any] = basic_agent.run(messages)
    assert "final_message" in result

def test_invalid_agent_creation(mock_llm: MagicMock) -> None:
    with pytest.raises(expected_exception=ValueError):
        config = AgentConfig(
            agent_id=1,
            plant_type="test_plant",
            llm=mock_llm,
            capabilities=get_agent_capabilities(AgentType.PAD_BASIC),
            emotional_model=None,
            tools=[]
        )
        create_agent(config, agent_type=AgentType.PAD_BASIC)

def test_tool_manager_dependencies(tool_manager: ToolManager) -> None:
    assert tool_manager.get_basic_tools() == [
        tool_manager.get_time_tool, 
        tool_manager.get_plant_information,
        tool_manager.get_sensor_data
    ]

@patch('agent.agent_tools.get_access_token')
@patch('agent.agent_tools.search_plants')
def test_plant_information_tool(mock_search: MagicMock, mock_token: MagicMock, tool_manager: ToolManager, mock_llm: MagicMock) -> None:
    mock_token.return_value = "test_token"
    mock_search.return_value = {"results": [{"pid": "test_plant"}]}
    tool_manager.llm = mock_llm
    mock_llm.invoke.return_value.content = "test_plant"
    
    result = tool_manager.get_plant_information(plant_name="test plant")
    assert mock_search.called
    assert mock_token.called