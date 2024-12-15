import time
import numpy as np
import wave
import os
import whisper
import RPi.GPIO as GPIO
import logging
from gtts import gTTS
import sounddevice as sd
import queue
import threading

logger = logging.getLogger(__name__)

# Audio Configuration Constants
SAMPLE_RATE = 44100
INPUT_CHANNELS = 1  # INMP441 is mono
OUTPUT_CHANNELS = 2  # WM8960 is stereo
DTYPE = 'float32'  # Changed to float32 for better processing
CHUNK_SIZE = 1024  # Buffer size for audio processing
GAIN = 5.0  # Increased gain
NOISE_GATE = 0.01  # Lowered noise gate

def find_audio_devices():
    """Find the I2S input and WM8960 output devices."""
    devices = sd.query_devices()
    input_device = None
    output_device = None
    
    for i, device in enumerate(devices):
        device_name = device['name'].lower()
        if 'i2s' in device_name and device['max_input_channels'] > 0:
            input_device = i
            logger.info(f"Found I2S input device at index {i}: {device['name']}")
        elif 'wm8960' in device_name and device['max_output_channels'] > 0:
            output_device = i
            logger.info(f"Found WM8960 output device at index {i}: {device['name']}")
    
    if input_device is None:
        raise RuntimeError("I2S microphone not found!")
    if output_device is None:
        raise RuntimeError("WM8960 audio output not found!")
    
    return input_device, output_device

def initialize_audio_devices():
    """Initialize and configure audio devices"""
    input_device, output_device = find_audio_devices()
    return input_device, output_device

def process_audio(data):
    """Process audio with noise gate and gain control."""
    # Calculate RMS value
    rms = np.sqrt(np.mean(np.square(data)))
    
    # Apply noise gate
    if rms < NOISE_GATE:
        return np.zeros_like(data)
    
    # Apply gain with soft clipping
    gained = data * GAIN
    # Use smoother clipping curve
    return np.tanh(gained) * 0.95

def record_audio(filename, duration, device_config):
    """Record audio using I2S microphone with real-time processing"""
    logger.info("Recording audio...")
    try:
        audio_queue = queue.Queue()
        recorded_chunks = []
        recording = True

        def audio_callback(indata, frames, time, status):
            if status:
                logger.debug(f"Status: {status}")
            if recording:
                # Ensure data is float32 and mono
                data = indata.copy()
                if data.dtype != np.float32:
                    data = data.astype(np.float32) / np.iinfo(data.dtype).max
                if data.shape[1] > 1:  # If stereo, convert to mono
                    data = np.mean(data, axis=1, keepdims=True)
                processed = process_audio(data)
                audio_queue.put(processed)

        # Start recording with callback
        with sd.InputStream(
            device=device_config['input_device'],
            channels=INPUT_CHANNELS,
            samplerate=SAMPLE_RATE,
            callback=audio_callback,
            blocksize=CHUNK_SIZE,
            dtype=DTYPE
        ):
            start_time = time.time()
            while time.time() - start_time < duration:
                try:
                    chunk = audio_queue.get(timeout=0.1)
                    if np.max(np.abs(chunk)) > NOISE_GATE:
                        recorded_chunks.append(chunk)
                    # Print a simple level meter
                    level = np.max(np.abs(chunk))
                    meter = '#' * int(level * 50)
                    logger.debug(f"Level: {meter:<50} {level:.2f}")
                except queue.Empty:
                    continue

        recording = False

        if recorded_chunks:
            # Combine all chunks
            recording_array = np.vstack(recorded_chunks)
            # Convert to 16-bit for wave file
            recording_array = (recording_array * np.float32(2**15)).astype(np.int16)
            
            with wave.open(filename, 'wb') as wf:
                wf.setnchannels(INPUT_CHANNELS)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(recording_array.tobytes())
            
            logger.info(f"Audio saved to {filename}")
            return True
        else:
            logger.warning("No audio recorded (silence)")
            return False
            
    except Exception as e:
        logger.error(f"Error recording audio: {str(e)}")
        raise

def play_audio(filename, device_config):
    """Play audio through WM8960 with improved processing"""
    logger.info("Playing audio...")
    try:
        # For MP3 files (from text_to_speech), use system command
        if filename.endswith('.mp3'):
            os.system(f"play -q {filename} -t alsa")
            return

        # For WAV files, use sounddevice with processing
        with wave.open(filename, 'rb') as wf:
            # Read the entire file
            data = wf.readframes(wf.getnframes())
            audio_array = np.frombuffer(data, dtype=np.int16)
            
            # Convert to float32 for processing
            audio_array = audio_array.astype(np.float32) / 32768.0
            
            # Reshape if stereo
            if wf.getnchannels() == 2:
                audio_array = audio_array.reshape(-1, 2)
            else:
                audio_array = audio_array.reshape(-1, 1)
                # If mono input but stereo output, duplicate to both channels
                if OUTPUT_CHANNELS == 2:
                    audio_array = np.column_stack((audio_array, audio_array))
            
            # Apply processing
            audio_array = process_audio(audio_array)
            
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
