import logging
import os
import time
from langchain_openai import ChatOpenAI
from transformers import pipeline

from agent_interaction import AgentEnvironment
from chroma_manager import ChromaManager
from emodel import EmotionalModel
import RPi.GPIO as GPIO

from talkers_and_listeners import play_audio, record_audio, text_to_speech, transcribe_audio

logger = logging.getLogger(__name__)


with open(".secrets/key","r") as f:
    key = f.read().strip()

with open(".secrets/key2", "r", encoding="utf-8") as f:
    langsmith = f.read().strip()
    
os.environ.update(
    {
        "LANGCHAIN_TRACING_V2": "true",
        "LANGCHAIN_API_KEY": langsmith,
        "LANGCHAIN_PROJECT": "talking_plant",
        "OPENAI_API_KEY": key,
    }
)
## Button 
BUTTON_PIN = 14 # GPIO pin number Needs to be changed to the correct pin number
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)


def init_main():
    llm = ChatOpenAI(model="gpt-4o-mini")
    logger.info("Initializing emotional model may take up to a few minutes...")
    emotion_pipeline = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
    )
    emotional_model = EmotionalModel(llm=llm,classifier=emotion_pipeline)
    logger.info("Emotional model initialized successfully")
    logger.info("Initializing agent environment...")
    chroma_manager = ChromaManager()
    logger.info("ChromaManager initialized successfully")
    agent_env = AgentEnvironment(llm=llm, emotional_model=emotional_model, chroma_manager=chroma_manager, plant_type="Dracaena trifasciata (SnakePlant)")
    agent_env.initialize_agent()
    return agent_env


def main() -> None:
    env = init_main()
    os.makedirs("./audio", exist_ok=True)
    while True:
        button_state = GPIO.input(BUTTON_PIN)
        if not button_state:
            logger.info("Button pressed. Recording audio...")
            start_time = time.time()
            while not GPIO.input(BUTTON_PIN):
                time.sleep(0.1)
            duration = time.time() - start_time
            record_audio("./audio/recording.wav", duration)
            input_text = transcribe_audio("./audio/recording.wav")
            if isinstance(input_text,str):
                env.run_agent(input_text)
            else:
                logger.error("Failed to transcribe audio")
                raise
            response = env.memory[-1].content
            text_to_speech(response, "./audio/response.mp3")
            play_audio("./audio/response.mp3")
        time.sleep(0.1)