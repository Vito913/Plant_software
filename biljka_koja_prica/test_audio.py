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

# Initialize GPIO
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

# Global variables for recording control
audio_queue = queue.Queue()
recording = False

def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    if recording:
        audio_queue.put(indata.copy())

def test_audio():
    global recording
    
    print("Press the button to start recording...")
    
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE,
                          channels=CHANNELS,
                          device=DEVICE_ID,
                          callback=audio_callback):
            
            # Wait for button press
            while GPIO.input(BUTTON_PIN):
                time.sleep(0.1)
            
            print("Recording started...")
            recording = True
            recorded_chunks = []
            
            # Record until button is released
            while not GPIO.input(BUTTON_PIN):
                try:
                    recorded_chunks.append(audio_queue.get_nowait())
                except queue.Empty:
                    time.sleep(0.01)
            
            recording = False
            print("Recording stopped!")
            
            # Get remaining chunks from queue
            while True:
                try:
                    recorded_chunks.append(audio_queue.get_nowait())
                except queue.Empty:
                    break
            
            if recorded_chunks:
                # Combine all chunks into one array
                recording_array = np.concatenate(recorded_chunks)
                
                print("Playing back...")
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
        print("\nStarting audio test...")
        
        while True:
            test_audio()
            
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        GPIO.cleanup()
