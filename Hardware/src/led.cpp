#include <Arduino.h>
#include "led.h"

const int LED_PIN_RED = 27;
const int LED_PIN_GREEN = 25;
const int LED_PIN_YELLOW = 26;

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
