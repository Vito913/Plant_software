import sounddevice as sd
import numpy as np
import time

# Audio parameters
SAMPLE_RATE = 44100
CHANNELS = 2
DEVICE_ID = 0  # Using the wm8960 device directly

def generate_test_tone(duration=2, frequency=440):
    """Generate a test tone."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), False)
    tone = np.sin(2 * np.pi * frequency * t)
    return np.column_stack([tone, tone])  # Stereo

def test_audio():
    try:
        # Print device info
        print("\nAvailable audio devices:")
        print(sd.query_devices())
        
        print("\nTesting audio output...")
        # Generate and play a test tone
        test_tone = generate_test_tone(duration=2, frequency=440)
        sd.play(test_tone, SAMPLE_RATE, device=DEVICE_ID)
        sd.wait()
        print("First tone complete")
        
        time.sleep(1)  # Wait a second
        
        # Try a different frequency
        test_tone = generate_test_tone(duration=2, frequency=880)
        sd.play(test_tone, SAMPLE_RATE, device=DEVICE_ID)
        sd.wait()
        print("Second tone complete")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_audio()
