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
    initialize_audio_devices,
    stop_audio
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

# Global state for process control
current_process = None
should_interrupt = False

def button_callback(channel):
    """Interrupt handler for button press"""
    global should_interrupt, current_process
    should_interrupt = True
    if current_process == "playing":
        stop_audio()

def main() -> None:
    # Initialize audio first
    init_audio()
    
    # Initialize the agent environment
    env = init_main()
    
    # Ensure audio directory exists
    os.makedirs("./audio", exist_ok=True)
    
    # Clean up any existing event detection
    try:
        GPIO.remove_event_detect(BUTTON_PIN)
    except:
        pass
        
    # Set up button interrupt with debounce
    try:
        GPIO.add_event_detect(BUTTON_PIN, GPIO.BOTH, callback=button_callback, bouncetime=200)
    except RuntimeError as e:
        logger.warning(f"Could not set up edge detection: {e}. Falling back to polling.")
    
    logger.info("System initialized. Ready for interaction.")
    
    global current_process, should_interrupt
    
    while True:
        current_state = GPIO.input(BUTTON_PIN)
        
        # Button pressed (LOW)
        if not current_state:
            try:
                should_interrupt = False
                current_process = "recording"
                logger.info("Button pressed. Recording audio...")
                
                # Record audio while button is pressed
                if record_audio("./audio/recording.wav", None, AUDIO_CONFIG):
                    if should_interrupt:
                        continue
                        
                    current_process = "transcribing"
                    logger.info("Processing recorded audio...")
                    input_text = transcribe_audio("./audio/recording.wav")
                    
                    if should_interrupt:
                        continue
                    
                    if not input_text:
                        if should_interrupt:
                            continue
                        current_process = "feedback"
                        logger.info("No speech detected or transcription failed, playing feedback...")
                        text_to_speech("I couldn't hear you clearly. Could you please try speaking again?", "./audio/feedback.mp3")
                        if should_interrupt:
                            continue
                        play_audio("./audio/feedback.mp3", AUDIO_CONFIG)
                        continue
                    
                    if should_interrupt:
                        continue
                        
                    logger.info(f"Successfully transcribed: {input_text}")
                    
                    # Process through agent
                    current_process = "thinking"
                    env.run_agent(input_text)
                    response = env.memory[-1].content
                    
                    if should_interrupt:
                        continue
                    
                    # Generate and play response
                    current_process = "speaking"
                    text_to_speech(response, "./audio/response.mp3")
                    if should_interrupt:
                        continue
                    current_process = "playing"
                    play_audio("./audio/response.mp3", AUDIO_CONFIG)
                else:
                    if should_interrupt:
                        continue
                    current_process = "feedback"
                    logger.info("No audio recorded (silence), playing feedback...")
                    text_to_speech("I didn't hear anything. Please press the button while speaking.", "./audio/feedback.mp3")
                    if should_interrupt:
                        continue
                    current_process = "playing"
                    play_audio("./audio/feedback.mp3", AUDIO_CONFIG)
                
            except Exception as e:
                logger.error(f"Error in interaction loop: {str(e)}")
                continue
            finally:
                current_process = None
        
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