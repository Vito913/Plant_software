import time
import numpy as np
import wave
import os
import whisper
import RPi.GPIO as GPIO
import logging
from gtts import gTTS
import sounddevice as sd

logger = logging.getLogger(__name__)

# Audio Configuration Constants
SAMPLE_RATE = 44100
INPUT_CHANNELS = 1  # INMP441 is mono
OUTPUT_CHANNELS = 2  # WM8960 is stereo
DTYPE = 'int32'  # For 24-bit audio in 32-bit container
CHUNK_SIZE = 1024  # Buffer size for audio processing

def initialize_audio_devices():
    """Initialize and return the I2S input (INMP441) and output (WM8960) devices"""
    devices = sd.query_devices()
    input_device = None
    output_device = None
    
    # Look for our devices
    for i, device in enumerate(devices):
        device_name = device['name'].lower()
        if 'i2s' in device_name and device['max_input_channels'] > 0:
            input_device = i
            logger.info(f"Found I2S input device (INMP441) at index {i}: {device['name']}")
        elif 'wm8960' in device_name and device['max_output_channels'] > 0:
            output_device = i
            logger.info(f"Found WM8960 output device at index {i}: {device['name']}")
    
    if input_device is None:
        raise RuntimeError("INMP441 I2S microphone not found!")
    if output_device is None:
        raise RuntimeError("WM8960 audio output not found!")
    
    return input_device, output_device

def record_audio(filename, duration, device_config):
    """Record audio using INMP441 I2S microphone"""
    logger.info("Recording audio")
    try:
        # Record audio with specific device settings
        recording = sd.rec(int(duration * SAMPLE_RATE),
                         samplerate=SAMPLE_RATE,
                         channels=INPUT_CHANNELS,
                         dtype=DTYPE,
                         device=device_config['input_device'])
        
        sd.wait()  # Wait until recording is finished
        
        # Convert 24-bit (in 32-bit container) to 16-bit for wave file
        recording = (recording * np.float32(2**8)).astype(np.int16)
        
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(INPUT_CHANNELS)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(recording.tobytes())
        
        logger.info(f"Audio saved to {filename}")
        
    except Exception as e:
        logger.error(f"Error recording audio: {str(e)}")
        raise

def play_audio(filename, device_config):
    """Play audio through WM8960"""
    logger.info("Playing audio")
    try:
        # For MP3 files (from text_to_speech), use system command
        if filename.endswith('.mp3'):
            os.system(f"play -q {filename} -t alsa")
            return
            
        # For WAV files, use sounddevice
        with wave.open(filename, 'rb') as wf:
            data = wf.readframes(wf.getnframes())
            audio_array = np.frombuffer(data, dtype=np.int16)
            
            # Reshape if stereo
            if wf.getnchannels() == 2:
                audio_array = audio_array.reshape(-1, 2)
            
            # Play through the WM8960
            sd.play(audio_array, 
                   samplerate=wf.getframerate(),
                   device=device_config['output_device'])
            sd.wait()
            
    except Exception as e:
        logger.error(f"Error playing audio: {str(e)}")
        raise

def transcribe_audio(filename):
    """Transcribe audio using Whisper"""
    logger.info("Transcribing audio...")
    try:
        result = model.transcribe(filename)
        logger.debug(f"Transcription: {result['text']}")
        return result["text"]
    except Exception as e:
        logger.error(f"Error transcribing audio: {str(e)}")
        raise

def text_to_speech(text, filename):
    """Convert text to speech using gTTS"""
    logger.info("Converting text to speech...")
    try:
        tts = gTTS(text=text, lang='en')
        tts.save(filename)
        logger.debug("Speech saved.")
    except Exception as e:
        logger.error(f"Error in text-to-speech conversion: {str(e)}")
        raise

# Load Whisper model at module initialization
try:
    model = whisper.load_model("base")
    logger.info("Whisper model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load Whisper model: {str(e)}")
    raise
