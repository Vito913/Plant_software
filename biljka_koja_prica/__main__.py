import logging
import os
import time
from langchain_openai import ChatOpenAI

from agent_interaction import AgentEnvironment
from chroma_manager import ChromaManager
from emodel import EmotionalModel
import RPi.GPIO as GPIO

from audio import (
    play_audio, 
    record_audio, 
    text_to_speech, 
    transcribe_audio, 
    initialize_audio_devices
)

logger = logging.getLogger(__name__)

# Audio Configuration
AUDIO_CONFIG = {}

# GPIO Configuration
BUTTON_PIN = 23  # Changed from 14 to 23
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

def init_audio():
    """Initialize audio devices"""
    try:
        AUDIO_CONFIG['input_device'], AUDIO_CONFIG['output_device'] = initialize_audio_devices()
        logger.info("Audio devices initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize audio devices: {str(e)}")
        raise

def init_main():
    """Initialize the main components of the application"""
    # OpenAI API key
    with open(".secrets/key", "r") as f:
        key = f.read().strip()

    # Hugging Face API key
    with open(".secrets/hf_key", "r") as f:
        emodel_key = f.read().strip()
    # Langsmith API key
    with open(".secrets/key2", "r") as f:
        langsmith = f.read().strip()
    
    os.environ.update(
        {
            "LANGCHAIN_TRACING_V2": "true",
            "LANGCHAIN_API_KEY": langsmith,
            "LANGCHAIN_PROJECT": "plant_2",
            "OPENAI_API_KEY": key,
        }
    )
    # Initialize AI components
    llm = ChatOpenAI(model="gpt-4o-mini")
    logger.info("Initializing emotional model...")

    emotional_model = EmotionalModel(llm=llm, api_token=emodel_key)
    logger.info("Emotional model initialized successfully")

    # Initialize agent environment
    logger.info("Initializing agent environment...")
    chroma_manager = ChromaManager()
    logger.info("ChromaManager initialized successfully")
    
    agent_env = AgentEnvironment(
        llm=llm,
        emotional_model=emotional_model,
        chroma_manager=chroma_manager,
        plant_type="Dracaena trifasciata (SnakePlant)"
    )
    agent_env.initialize_agent()
    return agent_env

def interaction_loop(audio_manager, agent, emotional_model):
    """Main interaction loop"""
    try:
        while True:
            # Record audio when button is pressed
            if GPIO.input(BUTTON_PIN) == GPIO.LOW:
                try:
                    audio_file = audio_manager.record_audio()
                    if audio_file:
                        # Process audio and get response
                        text = audio_manager.transcribe_audio(audio_file)
                        if text:
                            response = agent.get_response(text)
                            if response:
                                try:
                                    emotional_model.perform_appraisal(text, response)
                                except Exception as e:
                                    logger.warning(f"Emotional analysis failed, continuing without it: {str(e)}")
                                
                                audio_manager.text_to_speech(response)
                except Exception as e:
                    logger.error(f"Error processing audio: {str(e)}")
                    # Notify user of error through audio
                    error_msg = "Sorry, I had trouble processing that. Could you try again?"
                    audio_manager.text_to_speech(error_msg)
            
            time.sleep(0.1)  # Small delay to prevent CPU overuse
            
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
    except Exception as e:
        logger.error(f"Fatal error in interaction loop: {str(e)}")
        raise
    finally:
        GPIO.cleanup()

def main() -> None:
    # Initialize audio first
    init_audio()
    
    # Initialize the agent environment
    env = init_main()
    
    # Ensure audio directory exists
    os.makedirs("./audio", exist_ok=True)
    
    logger.info("System initialized. Ready for interaction.")
    
    interaction_loop(env, env, env.emotional_model)

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('plant.log'),
            logging.StreamHandler()
        ]
    )
    main()