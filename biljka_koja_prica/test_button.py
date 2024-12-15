import RPi.GPIO as GPIO
import time

# Configure GPIO
BUTTON_PIN = 23
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

print("Testing button on GPIO 23")
print("Press the button to see state changes")
print("Press Ctrl+C to exit")

try:
    while True:
        button_state = GPIO.input(BUTTON_PIN)
        if button_state == GPIO.LOW:
            print("Button is pressed!")
        else:
            print("Button is released")
        time.sleep(0.1)  # Small delay to prevent CPU overuse

except KeyboardInterrupt:
    print("\nExiting...")
finally:
    GPIO.cleanup()
    print("GPIO cleaned up")
