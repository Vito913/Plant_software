#include <Arduino.h>

#define CAPACITIVE_MOISTURE_SENSOR_PIN 34

#define LED_BUILTIN 2

void setup() {
    // Match exact setup order and values
    Serial.begin(9600);

    pinMode(LED_BUILTIN, OUTPUT);
}

void loop() {
    // Keep exact variable names
    int sensorValue = analogRead(CAPACITIVE_MOISTURE_SENSOR_PIN);
    
    // Match exact output format
    Serial.print("Sensor: ");
    Serial.println(sensorValue);
    
    delay(100);

}