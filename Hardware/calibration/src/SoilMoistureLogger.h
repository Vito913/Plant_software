#include <Arduino.h>

class SoilMoistureLogger {
private:
    const int sensorPin;
    const unsigned long logInterval;
    unsigned long lastLogTime;

public:
    SoilMoistureLogger(int pin, unsigned long interval = 5000) 
        : sensorPin(pin), logInterval(interval), lastLogTime(0) {}

    void begin() {
        pinMode(sensorPin, INPUT);
        Serial.begin(9600);
        Serial.println(F("Timestamp,Raw Value,Percentage"));
    }

    void update() {
        unsigned long currentTime = millis();
        
        if (currentTime - lastLogTime >= logInterval) {
            int rawValue = analogRead(sensorPin);
            int percentage = map(rawValue, 0, 1023, 0, 100);
            
            Serial.print(currentTime);
            Serial.print(F(","));
            Serial.print(rawValue);
            Serial.print(F(","));
            Serial.println(percentage);
            
            lastLogTime = currentTime;
        }
    }
};