import logging
import os
import time
from langchain_openai import ChatOpenAI

from agent_interaction import AgentEnvironment
from chroma_manager import ChromaManager
from emodel import EmotionalModel
from context_loader import ContextLoader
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
        AUDIO_CONFIG.update(initialize_audio_devices())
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
            "OPENAI_API_KEY": key,
            "HUGGINGFACEHUB_API_TOKEN": emodel_key,
            "LANGCHAIN_API_KEY": langsmith,
        }
    )

    # Initialize components
    llm = ChatOpenAI(temperature=0.7, model="gpt-4-1106-preview")
    emotional_model = EmotionalModel(llm=llm, api_token=emodel_key)
    chroma_manager = ChromaManager()
    
    # Load library context if it exists
    context_file = "./rotten_context.txt"
    if os.path.exists(context_file):
        try:
            loader = ContextLoader()
            chunks = loader.load_context(context_file)
            chroma_manager.add_context_chunks(chunks)
            logger.info("Successfully loaded context from rotten_context.txt")
        except Exception as e:
            logger.error(f"Failed to load context: {str(e)}")
    
    # Initialize agent with all components
    env = AgentEnvironment(
        llm=llm,
        emotional_model=emotional_model,
        chroma_manager=chroma_manager,
        plant_type="Sansevieria trifasciata"
    )
    env.initialize_agent()
    
    return env

def main() -> None:
    # Initialize audio first
    init_audio()
    
    # Initialize the agent environment
    env = init_main()
    
    # Ensure audio directory exists
    os.makedirs("./audio", exist_ok=True)
    
    logger.info("System initialized. Ready for interaction.")
    
    button_pressed = False
    while True:
        current_state = GPIO.input(BUTTON_PIN)
        
        # Button just pressed (transition from not pressed to pressed)
        if not current_state and not button_pressed:
            try:
                logger.info("Button pressed. Recording audio...")
                button_pressed = True
                
                # Record audio while button is pressed
                if record_audio("./audio/recording.wav", None, AUDIO_CONFIG):
                    logger.info("Processing recorded audio...")
                    input_text = transcribe_audio("./audio/recording.wav")
                    
                    if not input_text:
                        logger.info("No speech detected or transcription failed, playing feedback...")
                        text_to_speech("I couldn't hear you clearly. Could you please try speaking again?", "./audio/feedback.mp3")
                        play_audio("./audio/feedback.mp3", AUDIO_CONFIG)
                        continue
                    
                    logger.info(f"Successfully transcribed: {input_text}")
                    
                    # Process through agent
                    env.run_agent(input_text)
                    response = env.memory[-1].content
                    
                    # Generate and play response
                    text_to_speech(response, "./audio/response.mp3")
                    play_audio("./audio/response.mp3", AUDIO_CONFIG)
                else:
                    logger.info("No audio recorded (silence), playing feedback...")
                    text_to_speech("I didn't hear anything. Please press the button while speaking.", "./audio/feedback.mp3")
                    play_audio("./audio/feedback.mp3", AUDIO_CONFIG)
                
            except Exception as e:
                logger.error(f"Error in interaction loop: {str(e)}")
                continue
        
        # Button released
        elif current_state and button_pressed:
            button_pressed = False
            time.sleep(0.2)  # Debounce delay
            
        time.sleep(0.1)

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