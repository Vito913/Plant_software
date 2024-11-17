# LED Signal Reference List

## Single LED Signals

### Green LED

- 3 blinks (250ms): Successfully connected to WiFi
- 2 blinks (500ms): Successfully connected to MQTT broker
- 2 blinks (500ms): Initialization data loaded successfully
- 1 quick blink (100ms): Successfully published sensor data

### Yellow LED

- 1 blink (1000ms): Attempting to connect to WiFi
- 2 blinks (300ms): Sending initialization request
- 2 blinks (500ms): Initialization pending

### Red LED

- 3 blinks (250ms): Failed to connect to WiFi
- 5 rapid blinks (200ms): SPIFFS mounting error
- 1 blink (1000ms): Failed MQTT connection attempt
- 1 quick blink (100ms): Failed to publish sensor data
- 2 quick blinks (200ms): Shock detected and published
- 3 quick blinks (200ms): Failed to publish shock detection

## Multi-LED Signals

### Triple LED Blink (Red -> Yellow -> Green)

- 3 cycles (200ms each): MQTT connection failure after multiple attempts

### All LEDs

- Green, Yellow, Red in sequence (300ms each): Plant ID updated successfully

## Continuous or Repeated Signals

- Slow Yellow blink (1000ms on/off): WiFi disconnection detected

This enhanced LED feedback system provides a more detailed visual indication of the device's state, making it easier to diagnose issues and understand the current operation mode of the plant monitoring system.
