#ifndef LED_H
#define LED_H

#include <Arduino.h>

extern const int LED_PIN_RED;
extern const int LED_PIN_GREEN;
extern const int LED_PIN_YELLOW;

void initLEDs();
void blinkLed(int pin, int times, int delayTime);
void blinkTripleLed(int times, int delayTime);

#endif
