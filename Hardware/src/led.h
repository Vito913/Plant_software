#ifndef LED_H
#define LED_H

#include <Arduino.h>

#define LED_PIN_RED 27
#define LED_PIN_GREEN 25
#define LED_PIN_YELLOW 26

void initLEDs();
void blinkLed(int pin, int times, int delayTime);
void blinkTripleLed(int times, int delayTime);

#endif
