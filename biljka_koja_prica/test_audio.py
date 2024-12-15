import sounddevice as sd
import numpy as np
import RPi.GPIO as GPIO
import queue
import threading
import time

# Audio parameters
SAMPLE_RATE = 44100
CHANNELS = 1
DEVICE_ID = 1  # wm8960 card
BUTTON_PIN = 23  # Changed from 18 to 23 to match the working button configuration
CHUNK_SIZE = 1024  # For level monitoring

# Initialize GPIO
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

# Global variables for recording control
audio_queue = queue.Queue()
recording = False

def generate_test_tone(duration=1, frequency=440):
    """Generate a test tone for output testing."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), False)
    tone = np.sin(2 * np.pi * frequency * t)
    return tone.reshape(-1, 1)

def calculate_audio_level(data):
    """Calculate the RMS level of audio data."""
    return np.sqrt(np.mean(np.square(data)))

def audio_callback(indata, frames, time, status):
    if status:
        print(f"Status: {status}")
    if recording:
        audio_queue.put(indata.copy())
        # Show audio level
        level = calculate_audio_level(indata)
        bars = int(level * 200)
        print(f"Input Level: {'#' * bars}{' ' * (50 - bars)} {level:.4f}", end='\r')

def test_audio_devices():
    """Test if audio devices are properly configured."""
    try:
        print("\nTesting audio output with a test tone...")
        test_tone = generate_test_tone()
        sd.play(test_tone, SAMPLE_RATE, device=DEVICE_ID)
        sd.wait()
        print("Test tone played successfully!")
        
        print("\nTesting audio input configuration...")
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, device=DEVICE_ID):
            print("Audio input configured successfully!")
        return True
    except Exception as e:
        print(f"Audio device test failed: {e}")
        return False

def test_audio():
    global recording
    
    print("\nPress the button to start recording (hold to record, release to stop)...")
    
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE,
                          channels=CHANNELS,
                          device=DEVICE_ID,
                          callback=audio_callback,
                          blocksize=CHUNK_SIZE):
            
            # Wait for button press
            while GPIO.input(BUTTON_PIN):
                time.sleep(0.1)
            
            print("\nRecording started... (Release button to stop)")
            print("Monitoring audio levels:")
            recording = True
            recorded_chunks = []
            
            # Record until button is released
            while not GPIO.input(BUTTON_PIN):
                try:
                    recorded_chunks.append(audio_queue.get_nowait())
                except queue.Empty:
                    time.sleep(0.01)
            
            recording = False
            print("\nRecording stopped!")
            
            # Get remaining chunks from queue
            while True:
                try:
                    recorded_chunks.append(audio_queue.get_nowait())
                except queue.Empty:
                    break
            
            if recorded_chunks:
                # Combine all chunks into one array
                recording_array = np.concatenate(recorded_chunks)
                
                # Show recording statistics
                duration = len(recording_array) / SAMPLE_RATE
                max_amplitude = np.max(np.abs(recording_array))
                print(f"\nRecording stats:")
                print(f"Duration: {duration:.2f} seconds")
                print(f"Max amplitude: {max_amplitude:.4f}")
                
                print("\nPlaying back recorded audio...")
                sd.play(recording_array, SAMPLE_RATE, device=DEVICE_ID)
                sd.wait()
                print("Playback finished!")
            else:
                print("No audio recorded!")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        recording = False

if __name__ == "__main__":
    try:
        # List available audio devices
        print("\nAvailable audio devices:")
        print(sd.query_devices())
        
        # Test audio devices first
        if not test_audio_devices():
            print("Audio device test failed. Please check your configuration.")
            exit(1)
            
        print("\nStarting audio test...")
        while True:
            test_audio()
            
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        GPIO.cleanup()
