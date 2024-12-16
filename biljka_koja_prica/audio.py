import sounddevice as sd
import numpy as np
import time
import RPi.GPIO as GPIO
import queue
import wave
import os
import logging
import subprocess
from openai import OpenAI
from gtts import gTTS

logger = logging.getLogger(__name__)

# Audio parameters
SAMPLE_RATE = None  # Will be set after device initialization
INPUT_CHANNELS = 1  # INMP441 is mono
OUTPUT_CHANNELS = 2  # WM8960 is stereo
DTYPE = 'float32'  # Changed from int32 to float32
CHUNK_SIZE = 2048  # Increased from 1024 to help with overflow
BUTTON_PIN = 23
GAIN = 8.0  # Adjusted from 10.0
NOISE_GATE = 0.001

# Global state for audio interruption
is_playing = False
should_stop = False
current_process = None

def find_audio_devices():
    """Find both I2S input and WM8960 output devices"""
    devices = sd.query_devices()
    input_device = None
    output_device = None
    hw_card = None
    input_samplerate = 44100  # Force 44100Hz for compatibility
    output_samplerate = 44100  # Force 44100Hz for compatibility
    
    logger.info("Available audio devices:")
    for i, device in enumerate(devices):
        logger.info(f"Device {i}: {device['name']} (in: {device['max_input_channels']}, out: {device['max_output_channels']}, default samplerate: {device['default_samplerate']})")
        device_name = device['name'].lower()
        if device['max_input_channels'] > 0:  # Any input device
            input_device = i
        if 'wm8960' in device_name:
            if 'hw:' in device_name:
                # Extract the hardware card number from the name (e.g., "hw:1,0" -> "1")
                hw_card = device_name.split('hw:')[1].split(',')[0]
            if device['max_output_channels'] > 0:
                output_device = i
    
    return {
        'input_device': input_device, 
        'output_device': output_device,
        'input_samplerate': input_samplerate,
        'output_samplerate': output_samplerate,
        'hw_card': hw_card
    }

def initialize_audio_devices():
    """Initialize and return the audio devices"""
    device_config = find_audio_devices()
    
    if device_config['input_device'] is None:
        raise RuntimeError("Could not find I2S input device")
    if device_config['output_device'] is None:
        raise RuntimeError("Could not find WM8960 output device")
    
    global SAMPLE_RATE
    SAMPLE_RATE = device_config['input_samplerate']
    
    return device_config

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
    global current_process
    logger.info("Starting audio recording...")
    try:
        # Initialize recording parameters
        frames = []
        q = queue.Queue()
        is_recording = True
        
        def callback(indata, frames, time, status):
            if status:
                logger.warning(f"Audio callback status: {status}")
            processed = process_audio(indata.copy())
            q.put(processed)
        
        # Start recording stream
        with sd.InputStream(device=device_config['input_device'],
                          channels=INPUT_CHANNELS,
                          callback=callback,
                          samplerate=44100,
                          blocksize=CHUNK_SIZE):
            logger.info("Recording started...")
            
            # Record until button is released or duration is reached
            start_time = time.time()
            while is_recording:
                if duration and (time.time() - start_time) >= duration:
                    break
                
                # Check button state
                if GPIO.input(BUTTON_PIN) == GPIO.HIGH:  # Button released
                    break
                
                try:
                    data = q.get(timeout=0.1)
                    if data is not None:
                        frames.append(data)
                except queue.Empty:
                    continue  # No data available
        
        if not frames:  # No audio recorded
            return False
            
        # Save recorded audio
        audio_data = np.concatenate(frames, axis=0)
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(INPUT_CHANNELS)
            wf.setsampwidth(2)  # 16-bit audio
            wf.setframerate(44100)
            wf.writeframes((audio_data * 32767).astype(np.int16).tobytes())
        
        logger.info(f"Audio saved to {filename}")
        return True
        
    except Exception as e:
        logger.error(f"Error recording audio: {str(e)}")
        return False

def stop_audio():
    """Stop current audio playback"""
    global should_stop, is_playing
    should_stop = True
    is_playing = False
    sd.stop()
    # Kill any running play processes
    try:
        subprocess.run(['pkill', '-f', 'play'], check=False)
    except Exception as e:
        logger.error(f"Error killing play process: {e}")

def button_callback(channel):
    """Callback for button press - now handles interrupting playback"""
    global should_stop
    if is_playing:
        stop_audio()

def play_audio(filename, device_config):
    """Play audio through WM8960"""
    global is_playing, should_stop, current_process
    logger.info(f"Playing audio from {filename}")
    try:
        is_playing = True
        should_stop = False
        
        if filename.endswith('.mp3'):
            # Use sox for MP3 playback with explicit device
            hw_card = device_config.get('hw_card', '1')
            logger.info(f"Playing MP3 on ALSA device hw:{hw_card}")
            
            # Start play process
            process = subprocess.Popen(['play', filename], 
                                    stdout=subprocess.PIPE, 
                                    stderr=subprocess.PIPE)
            
            # Wait for process while checking for interruption
            while process.poll() is None:
                if GPIO.input(BUTTON_PIN) == GPIO.LOW:  # Button pressed
                    process.terminate()
                    process.wait()
                    logger.info("Audio playback interrupted")
                    return
                time.sleep(0.05)
                
        else:
            # Use sounddevice for WAV playback
            with wave.open(filename, 'rb') as wf:
                data = wf.readframes(wf.getnframes())
                audio_array = np.frombuffer(data, dtype=np.int16)
                
                if wf.getnchannels() == 2:
                    audio_array = audio_array.reshape(-1, 2)
                
                sd.play(audio_array, 
                       samplerate=44100,
                       device=device_config['output_device'])
                
                # Wait but check for interruption
                while sd.get_stream().active:
                    if GPIO.input(BUTTON_PIN) == GPIO.LOW:  # Button pressed
                        sd.stop()
                        logger.info("Audio playback interrupted")
                        return
                    sd.sleep(50)  # Sleep in smaller chunks to check button state
                
    except Exception as e:
        logger.error(f"Error playing audio: {str(e)}")
        raise
    finally:
        is_playing = False
        should_stop = False

def transcribe_audio(filename):
    """Transcribe audio using OpenAI's Whisper API"""
    logger.info(f"Starting transcription of {filename}...")
    try:
        # Check if file exists and has content
        if not os.path.exists(filename):
            logger.error(f"Audio file {filename} does not exist")
            return None
            
        if os.path.getsize(filename) < 1024:  # Less than 1KB is probably silence
            logger.info("Audio file is too small (likely silence), skipping transcription")
            return None
            
        client = OpenAI()  # This will use OPENAI_API_KEY from environment
        
        with open(filename, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="text"
            )
            
        if not transcription or not transcription.strip():
            logger.warning("Transcription completed but returned empty result")
            return None
            
        logger.info(f"Transcription completed successfully: {transcription[:50]}...")
        return transcription
        
    except Exception as e:
        logger.error(f"Error transcribing audio: {str(e)}")
        return None

def text_to_speech(text, filename):
    """Convert text to speech using gtts"""
    logger.info("Converting text to speech...")
    try:
        # Configure gTTS to match our audio settings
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
    GPIO.add_event_detect(BUTTON_PIN, GPIO.RISING, callback=button_callback)
    
    device_config = initialize_audio_devices()
    
    try:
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
