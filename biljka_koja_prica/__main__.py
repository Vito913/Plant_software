import logging
import os
import time
from langchain_openai import ChatOpenAI
from transformers import pipeline
import sounddevice as sd

from agent_interaction import AgentEnvironment
from chroma_manager import ChromaManager
from emodel import EmotionalModel
import RPi.GPIO as GPIO

from talkers_and_listeners import (
    play_audio, 
    record_audio, 
    text_to_speech, 
    transcribe_audio, 
    initialize_audio_devices
)

logger = logging.getLogger(__name__)

# Audio Configuration
AUDIO_CONFIG = {
    'input_device': None,
    'output_device': None,
}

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
    # Load API keys
    with open(".secrets/key", "r") as f:
        key = f.read().strip()

    with open(".secrets/key2", "r", encoding="utf-8") as f:
        langsmith = f.read().strip()
    
    os.environ.update({
        "LANGCHAIN_TRACING_V2": "true",
        "LANGCHAIN_API_KEY": langsmith,
        "LANGCHAIN_PROJECT": "talking_plant",
        "OPENAI_API_KEY": key,
    })

    # Initialize AI components
    llm = ChatOpenAI(model="gpt-4o-mini")
    logger.info("Initializing emotional model...")
    emotion_pipeline = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
    )
    emotional_model = EmotionalModel(llm=llm, classifier=emotion_pipeline)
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

def main() -> None:
    # Initialize audio first
    init_audio()
    
    # Initialize the agent environment
    env = init_main()
    
    # Ensure audio directory exists
    os.makedirs("./audio", exist_ok=True)
    
    logger.info("System initialized. Ready for interaction.")
    
    while True:
        button_state = GPIO.input(BUTTON_PIN)
        if not button_state:  # Button pressed
            try:
                logger.info("Button pressed. Recording audio...")
                start_time = time.time()
                
                # Wait for button release
                while not GPIO.input(BUTTON_PIN):
                    time.sleep(0.1)
                
                duration = time.time() - start_time
                
                # Only process if duration is meaningful
                if duration < 0.5:
                    logger.info("Button press too short, ignoring...")
                    continue
                
                # Record and process audio
                if record_audio("./audio/recording.wav", duration, AUDIO_CONFIG):
                    input_text = transcribe_audio("./audio/recording.wav")
                    
                    if not isinstance(input_text, str) or not input_text.strip():
                        logger.error("Failed to transcribe audio or empty transcription")
                        continue
                    
                    # Process through agent
                    env.run_agent(input_text)
                    response = env.memory[-1].content
                    
                    # Generate and play response
                    text_to_speech(response, "./audio/response.mp3")
                    play_audio("./audio/response.mp3", AUDIO_CONFIG)
                else:
                    logger.info("No audio recorded (silence), skipping processing")
                
            except Exception as e:
                logger.error(f"Error in interaction loop: {str(e)}")
                continue
                
        time.sleep(0.1)

if __name__ == "__main__":
    main()