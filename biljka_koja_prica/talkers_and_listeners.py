import time
import sounddevice as sd
import numpy as np
import wave
import os
import whisper
import RPi.GPIO as GPIO
import logging
from gtts import gTTS

logger = logging.getLogger(__name__)



# Load Whisper model
model = whisper.load_model("base")

## Sound

def record_audio(filename,duration):
    fs = 16000 # CHANGE THIS BASED ON THE MICROPHONE
    logger.info("Recording audio")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1) #Recording CHANNEL NEEDS TO BE CHANGED BASED ON MICROPHONE
    sd.wait()
    recording = recording.astype(np.int16)  # Convert to int16 format
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)  # Mono
        wf.setsampwidth(2)  # 2 bytes per sample (16 bits)
        wf.setframerate(fs)
        wf.writeframes(recording.tobytes())
    logger.info(f"Audio saved to {filename}")


def transcribe_audio(filename):
    logger.info("Transcribing audio...")
    result = model.transcribe(filename)
    logger.debug("Transcription:", result["text"])
    return result["text"]


def text_to_speech(text, filename):
    logger.info("Converting text to speech...")
    tts = gTTS(text=text, lang='en')
    tts.save(filename)
    logger.debug("Speech saved.")
    

def play_audio(filename):
    logger.info("Playing audio...")
    os.system(f"aplay {filename}")
    
