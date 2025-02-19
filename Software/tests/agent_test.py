import pytest
from unittest.mock import MagicMock

from langchain_openai import ChatOpenAI
from agent import PlantAgent, ToolManager
from agent import create_agent
from helpers.agent_helpers import get_agent_capabilities
from used_types import AgentCapabilities, AgentConfig, AgentType
from database import Database


@pytest.fixture
def mock_llm() -> MagicMock:
    llm = MagicMock(spec=ChatOpenAI)
    llm.invoke.return_value = MagicMock(content="Test response")
    return llm


@pytest.fixture
def mock_database() -> MagicMock:
    return MagicMock(spec=Database)


@pytest.fixture
def tool_manager(mock_database: MagicMock) -> ToolManager:
    agents_capabilities: AgentCapabilities = get_agent_capabilities(
        agent_type=AgentType.SENSOR_RAW
    )
    tm = ToolManager(agents_capabilities)
    tm.database = mock_database
    return tm


@pytest.fixture
def basic_agent(mock_llm: MagicMock) -> PlantAgent:
    capabilities: AgentCapabilities = get_agent_capabilities(
        agent_type=AgentType.SENSOR_RAW
    )
    return PlantAgent(
        plant_type="test_plant",
        llm=mock_llm,
        agent_id=1,
        capabilities=capabilities,
        tools=[],
        emotional_model=None,
    )


def test_agent_initialization(basic_agent: PlantAgent) -> None:
    assert basic_agent.plant_type == "test_plant"
    assert basic_agent.agent_id == 1
    assert basic_agent.call_count == 0


def test_get_agent_capabilities() -> None:
    capabilities: AgentCapabilities = get_agent_capabilities(
        agent_type=AgentType.SENSOR_RAW
    )
    assert capabilities.raw_input
    assert not capabilities.emodel
    assert "none" in capabilities.appraisal_type
    assert not capabilities.memory_enabled


def test_create_basic_agent(mock_llm: MagicMock) -> None:
    config = AgentConfig(
        agent_id=1,
        plant_type="test_plant",
        llm=mock_llm,
        capabilities=get_agent_capabilities(agent_type=AgentType.SENSOR_RAW),
        emotional_model=None,
        tools=[],
    )
    agent: PlantAgent = create_agent(config=config, agent_type=AgentType.SENSOR_RAW)
    assert isinstance(agent, PlantAgent)


def test_tool_manager_initialization(tool_manager: ToolManager) -> None:
    assert tool_manager.database is not None
    assert not tool_manager.emotional_model
    assert tool_manager.llm is None
