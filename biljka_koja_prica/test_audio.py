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
GAIN = 4.0  # Increased gain
NOISE_GATE = 0.01  # Noise gate threshold

def find_wm8960_device():
    """Find the WM8960 device index."""
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if "wm8960" in dev['name'].lower():
            return i
    return None

def process_audio(data, gain=GAIN):
    """Process audio with noise gate and gain."""
    # Calculate RMS value for noise gate
    rms = np.sqrt(np.mean(np.square(data)))
    
    # Apply noise gate
    if rms < NOISE_GATE:
        return np.zeros_like(data)
    
    # Apply gain with soft clipping
    gained = data * gain
    return np.clip(gained, -0.95, 0.95)  # Prevent clipping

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
            if status and status.output_underflow:
                print('Output underflow: increase blocksize?')
            if recording:
                # Process and queue the audio
                processed = process_audio(indata)
                audio_queue.put(processed.copy())

        # Main recording/playback loop
        with sd.InputStream(
            device=device_index,
            channels=CHANNELS,
            samplerate=SAMPLE_RATE,
            callback=audio_callback,
            blocksize=CHUNK_SIZE
        ):
            # Create output stream for playback
            output_stream = sd.OutputStream(
                device=device_index,
                channels=CHANNELS,
                samplerate=SAMPLE_RATE,
                blocksize=CHUNK_SIZE
            )
            output_stream.start()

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
                            if np.max(np.abs(chunk)) > NOISE_GATE:  # Only keep chunks above noise gate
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
                        chunk = audio_queue.get()
                        if np.max(np.abs(chunk)) > NOISE_GATE:  # Only keep chunks above noise gate
                            recorded_chunks.append(chunk)
                    
                    if recorded_chunks:
                        # Combine all chunks and ensure proper format
                        recording_array = np.vstack(recorded_chunks)
                        # Ensure float32 format and proper range
                        recording_array = recording_array.astype(np.float32)
                        
                        duration = len(recording_array) / SAMPLE_RATE
                        print(f"Recorded {duration:.1f} seconds of audio")
                        
                        # Play back the recording using output stream
                        print("Playing back...")
                        try:
                            output_stream.write(recording_array)
                            print("\nReady for next recording!")
                        except Exception as e:
                            print(f"Playback error: {e}")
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
