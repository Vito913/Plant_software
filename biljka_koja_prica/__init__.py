
# Core components
from .agent import PlantAgent
from .agent_interaction import AgentEnvironment
from .agent_types import PadValues, EmotionalEvent, EmotionalEpisode
from .emodel import EmotionalModel

# Audio handling
from .audio import (
    record_audio,
    play_audio,
    text_to_speech,
    transcribe_audio,
    initialize_audio_devices
)

# Storage and tools
from .chroma_manager import ChromaManager
from .agent_tools import ToolManager

__version__ = '0.1.0'
__package_name__ = 'plant_agent'

__all__ = [
    'PlantAgent',
    'AgentEnvironment',
    'PadValues',
    'EmotionalEvent',
    'EmotionalEpisode',
    'EmotionalModel',
    'record_audio',
    'play_audio', 
    'text_to_speech',
    'transcribe_audio',
    'initialize_audio_devices',
    'ChromaManager',
    'ToolManager'
]