import sounddevice as sd
import numpy as np
import time
import RPi.GPIO as GPIO
import queue
import threading
import sys

# Audio parameters
SAMPLE_RATE = 44100
CHANNELS = 2
BUTTON_PIN = 23
CHUNK_SIZE = 1024
GAIN = 2.0  # Reduced gain to prevent feedback

def find_wm8960_device():
    """Find the WM8960 device index."""
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if "wm8960" in dev['name'].lower():
            return i
    return None

def amplify_audio(data, gain=GAIN):
    """Amplify audio data with clipping prevention."""
    # Normalize to -1 to 1 range first
    max_val = np.max(np.abs(data))
    if max_val > 0:
        normalized = data / max_val
    else:
        normalized = data
    
    # Apply gain with soft clipping
    amplified = np.tanh(normalized * gain)
    return amplified * 0.8  # Reduce output volume slightly

def test_audio():
    # Initialize GPIO
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    
    try:
        # Find WM8960 device
        device_index = find_wm8960_device()
        if device_index is None:
            print("WM8960 device not found!")
            return

        print("\nPress and hold the button to record, release to play back.")
        print("Press Ctrl+C to exit.")
        
        # Create a queue for audio chunks
        audio_queue = queue.Queue()
        recording = False
        
        def audio_callback(indata, frames, time, status):
            """Callback to handle incoming audio data"""
            if status:
                print(f"Status: {status}")
            if recording:
                # Apply gain control
                amplified_data = amplify_audio(indata)
                audio_queue.put(amplified_data.copy())

        # Main recording/playback loop
        with sd.InputStream(
            device=device_index,
            channels=CHANNELS,
            samplerate=SAMPLE_RATE,
            callback=audio_callback,
            blocksize=CHUNK_SIZE
        ):
            while True:
                try:
                    # Clear the queue
                    while not audio_queue.empty():
                        audio_queue.get()
                    
                    # Wait for button press
                    while GPIO.input(BUTTON_PIN):
                        time.sleep(0.1)
                    
                    # Button pressed, start recording
                    print("\nRecording... (Release button to stop)")
                    recording = True
                    recorded_chunks = []
                    
                    # Record while button is pressed
                    while not GPIO.input(BUTTON_PIN):
                        try:
                            chunk = audio_queue.get(timeout=0.1)
                            recorded_chunks.append(chunk)
                            # Print a simple level meter
                            level = np.max(np.abs(chunk))
                            meter = '#' * int(level * 50)
                            print(f"\rLevel: {meter:<50} {level:.2f}", end='', flush=True)
                        except queue.Empty:
                            continue
                    
                    recording = False
                    print("\nRecording stopped!")
                    
                    # Get any remaining chunks from the queue
                    while not audio_queue.empty():
                        recorded_chunks.append(audio_queue.get())
                    
                    if recorded_chunks:
                        # Combine all chunks
                        recording_array = np.vstack(recorded_chunks)
                        duration = len(recording_array) / SAMPLE_RATE
                        print(f"Recorded {duration:.1f} seconds of audio")
                        
                        # Mute input during playback to prevent feedback
                        print("Playing back...")
                        sd.play(recording_array, SAMPLE_RATE, device=device_index)
                        sd.wait()
                        print("\nReady for next recording!")
                    else:
                        print("No audio recorded!")
                    
                except Exception as e:
                    print(f"Error during recording/playback: {e}")
                    time.sleep(1)  # Pause before retrying
                
    except KeyboardInterrupt:
        print("\nExiting...")
    except Exception as e:
        print(f"Test failed: {e}")
    finally:
        GPIO.cleanup()

if __name__ == "__main__":
    test_audio()
