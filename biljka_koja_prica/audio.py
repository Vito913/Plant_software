import sounddevice as sd
import numpy as np
import time
import RPi.GPIO as GPIO
import queue
import wave
import os
import logging
from openai import OpenAI
from gtts import gTTS

logger = logging.getLogger(__name__)

# Audio parameters
SAMPLE_RATE = 44100
INPUT_CHANNELS = 1  # INMP441 is mono
OUTPUT_CHANNELS = 2  # WM8960 is stereo
DTYPE = 'float32'  # Changed from int32 to float32
CHUNK_SIZE = 2048  # Increased from 1024 to help with overflow
BUTTON_PIN = 23
GAIN = 8.0  # Adjusted from 10.0
NOISE_GATE = 0.001

def find_audio_devices():
    """Find both I2S input and WM8960 output devices"""
    devices = sd.query_devices()
    input_device = None
    output_device = None
    
    logger.info("Available audio devices:")
    for i, device in enumerate(devices):
        logger.info(f"Device {i}: {device['name']} (in: {device['max_input_channels']}, out: {device['max_output_channels']})")
        device_name = device['name'].lower()
        if 'i2s' in device_name and device['max_input_channels'] > 0:
            input_device = i
        elif 'wm8960' in device_name and device['max_output_channels'] > 0:
            output_device = i
    
    return input_device, output_device

def initialize_audio_devices():
    """Initialize and return the audio devices"""
    input_device, output_device = find_audio_devices()
    
    if input_device is None:
        raise RuntimeError("I2S input device not found!")
    if output_device is None:
        raise RuntimeError("WM8960 output device not found!")
    
    logger.info(f"Found input device at index {input_device}")
    logger.info(f"Found output device at index {output_device}")
    
    return input_device, output_device

def process_audio(data):
    """Process audio with noise gate and gain control"""
    # Convert to float32 for processing
    data = data.astype(np.float32)
    
    # Calculate RMS value safely
    squared = np.square(data)
    mean_squared = np.mean(squared) if squared.size > 0 else 0
    rms = np.sqrt(max(mean_squared, 0))
    
    # Apply noise gate
    if rms < NOISE_GATE:
        data = np.zeros_like(data)
    else:
        # Apply gain with clipping prevention
        data = np.clip(data * GAIN, -1.0, 1.0)
    
    return data

def record_audio(filename, duration, device_config):
    """Record audio using I2S microphone. If duration is None, record until button is released."""
    logger.info("Starting audio recording...")
    try:
        audio_queue = queue.Queue()
        recording = True

        def audio_callback(indata, frames, time, status):
            if status:
                logger.warning(f"Audio status: {status}")
            if recording:
                processed = process_audio(indata.copy())
                audio_queue.put(processed)

        # Record audio
        with sd.InputStream(
            device=device_config['input_device'],
            channels=INPUT_CHANNELS,
            samplerate=SAMPLE_RATE,
            callback=audio_callback,
            dtype=DTYPE,
            blocksize=CHUNK_SIZE
        ) as stream:
            chunks = []
            
            if duration is None:
                # Record until button is released
                while not GPIO.input(BUTTON_PIN):
                    try:
                        chunk = audio_queue.get(timeout=0.1)
                        chunks.append(chunk)
                    except queue.Empty:
                        continue
            else:
                # Record for specified duration
                end_time = time.time() + duration
                while time.time() < end_time:
                    try:
                        chunk = audio_queue.get(timeout=0.1)
                        chunks.append(chunk)
                    except queue.Empty:
                        continue
            
            recording = False
            
            # Combine and save audio
            if chunks:
                audio_data = np.vstack(chunks)
                
                # Check if the audio contains any non-zero values
                if np.any(audio_data != 0):
                    # Scale to 16-bit PCM
                    audio_data = np.clip(audio_data, -1.0, 1.0)
                    audio_data = (audio_data * 32767).astype(np.int16)
                    
                    with wave.open(filename, 'wb') as wf:
                        wf.setnchannels(INPUT_CHANNELS)
                        wf.setsampwidth(2)  # 16-bit
                        wf.setframerate(SAMPLE_RATE)
                        wf.writeframes(audio_data.tobytes())
                    
                    logger.info(f"Audio saved to {filename}")
                    return True
                else:
                    logger.info("Audio contains only silence")
                    return False
            else:
                logger.warning("No audio chunks recorded")
                return False

    except Exception as e:
        logger.error(f"Error recording audio: {str(e)}")
        return False

def play_audio(filename, device_config):
    """Play audio through WM8960"""
    logger.info(f"Playing audio from {filename}")
    try:
        if filename.endswith('.mp3'):
            # Use sox for MP3 playback with explicit ALSA device
            os.system(f'play {filename} -t alsa hw:1,0')  # card 1, device 0 is the WM8960
        else:
            # Use sounddevice for WAV playback
            with wave.open(filename, 'rb') as wf:
                data = wf.readframes(wf.getnframes())
                audio_array = np.frombuffer(data, dtype=np.int16)
                
                if wf.getnchannels() == 2:
                    audio_array = audio_array.reshape(-1, 2)
                
                sd.play(audio_array, 
                       samplerate=wf.getframerate(),
                       device=device_config['output_device'])
                sd.wait()
    except Exception as e:
        logger.error(f"Error playing audio: {str(e)}")
        raise

def transcribe_audio(filename):
    """Transcribe audio using OpenAI's Whisper API"""
    logger.info("Transcribing audio...")
    try:
        client = OpenAI()  # This will use OPENAI_API_KEY from environment
        
        with open(filename, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="text"
            )
            
        logger.info("Transcription completed")
        return transcription
        
    except Exception as e:
        logger.error(f"Error transcribing audio: {str(e)}")
        return None

def text_to_speech(text, filename):
    """Convert text to speech using gtts"""
    logger.info("Converting text to speech...")
    try:
        tts = gTTS(text=text, lang='en')
        tts.save(filename)
        logger.info(f"Speech saved to {filename}")
    except Exception as e:
        logger.error(f"Error in text-to-speech conversion: {str(e)}")
        raise

def test_audio():
    """Test audio recording and playback"""
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    
    device_config = {
    }
    
    try:
        device_config['input_device'], device_config['output_device'] = initialize_audio_devices()
        logger.info("Audio devices initialized successfully")
        
        print("\nPress and hold the button to record, release to play back.")
        print("Press Ctrl+C to exit.")
        
        while True:
            if not GPIO.input(BUTTON_PIN):
                start_time = time.time()
                while not GPIO.input(BUTTON_PIN):
                    time.sleep(0.1)
                duration = time.time() - start_time
                
                record_audio("./test_recording.wav", duration, device_config)
                play_audio("./test_recording.wav", device_config)
                
    except KeyboardInterrupt:
        print("\nExiting...")
    except Exception as e:
        logger.error(f"Test failed: {e}")
    finally:
        GPIO.cleanup()

if __name__ == "__main__":
    test_audio()
