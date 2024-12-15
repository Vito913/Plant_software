import sounddevice as sd
import numpy as np
import time
import sys

# Audio parameters
SAMPLE_RATE = 44100
CHANNELS = 2

def generate_test_tone(duration=2, frequency=440):
    """Generate a test tone."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), False)
    tone = np.sin(2 * np.pi * frequency * t) * 0.5
    return np.column_stack([tone, tone])

def test_device(device_id, device_info):
    """Test a specific audio device."""
    print(f"\n=== Testing device {device_id}: {device_info['name']} ===")
    try:
        test_tone = generate_test_tone(duration=2, frequency=440)
        
        # Try to play sound
        print(f"Playing tone on device {device_id}")
        sd.play(test_tone, SAMPLE_RATE, device=device_id)
        sd.wait()
        print(f"Completed playback on device {device_id}")
        
    except Exception as e:
        print(f"Error on device {device_id}: {e}")

def test_audio():
    try:
        # Print all devices
        print("\nAvailable audio devices:")
        devices = sd.query_devices()
        for i, dev in enumerate(devices):
            print(f"  {i} {dev['name']}, {dev['hostapi']} ({dev['max_input_channels']} in, {dev['max_output_channels']} out)")
        
        # Test specific devices we're interested in
        test_devices = []
        
        # Find our target devices
        for i, dev in enumerate(devices):
            name = dev['name'].lower()
            if any(x in name for x in ['wm8960', 'hw:1,0']):
                test_devices.append((i, dev))
        
        if not test_devices:
            print("\nNo WM8960 devices found!")
            return
            
        # Test each device
        for device_id, device_info in test_devices:
            test_device(device_id, device_info)
            time.sleep(1)  # Wait between tests
            
    except Exception as e:
        print(f"\nGlobal error: {e}")
    finally:
        print("\n=== Test Complete ===")

if __name__ == "__main__":
    test_audio()
