#include <Arduino.h>
#include "led.h"


void initLEDs() {
    pinMode(LED_PIN_RED, OUTPUT);
    pinMode(LED_PIN_GREEN, OUTPUT);
    pinMode(LED_PIN_YELLOW, OUTPUT);
}

void blinkLed(int pin, int times, int delayTime) {
    for (int i = 0; i < times; i++) {
        digitalWrite(pin, HIGH);
        delay(delayTime);
        digitalWrite(pin, LOW);
        delay(delayTime);
    }
}

void blinkTripleLed(int times, int delayTime) {
    for (int i = 0; i < times; i++) {
        digitalWrite(LED_PIN_RED, HIGH);
        delay(delayTime);
        digitalWrite(LED_PIN_RED, LOW);
        digitalWrite(LED_PIN_YELLOW, HIGH);
        delay(delayTime);
        digitalWrite(LED_PIN_YELLOW, LOW);
        digitalWrite(LED_PIN_GREEN, HIGH);
        delay(delayTime);
        digitalWrite(LED_PIN_GREEN, LOW);
        delay(delayTime);
    }
}
