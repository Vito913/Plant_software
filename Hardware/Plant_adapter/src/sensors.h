#ifndef SENSORS_H
#define SENSORS_H

#include <Arduino.h>
#include "DHT.h"

// Sensor structs
struct RawColorData {    // Contains the raw color data
    uint16_t red;
    uint16_t green;
    uint16_t blue;
    uint16_t clear;
};

struct ProcessedLightData {    // All of the light data combined
    RawColorData rawData;      // Embed the raw data
    float lux;
    float colorTemp;
    String dominantColor;
    float rgb_ratio[3];
};

// Pin and type definitions

#define DHTTYPE DHT11

#define HUMIDITY_SENSOR_PIN 32
#define CAPACITIVE_MOISTURE_SENSOR_PIN 34
#define SHOCK_SENSOR_PIN 36

// BH1745 constants
#define BH1745_MAX_LUX 40000.0
#define BH1745_ADDR 0x38
#define SDA_PIN 21
#define SCL_PIN 22

#define SAMPLES_TO_AVERAGE 3
#define MIN_VALID_READING 1
#define LUX_CALIBRATION_FACTOR 5.0

// BH1745 registers
#define BH1745_SYSTEM_CONTROL 0x40
#define BH1745_MODE_CONTROL1 0x41
#define BH1745_MODE_CONTROL2 0x42
#define BH1745_MODE_CONTROL3 0x44
#define BH1745_RED_DATA_LSBs 0x50
#define BH1745_GREEN_DATA_LSBs 0x52
#define BH1745_BLUE_DATA_LSBs 0x54
#define BH1745_CLEAR_DATA_LSBs 0x56

// Function declarations
void initSensors();
void handleSensors();
String dataPacketSensorData(int plant_id);
bool checkSensor();
bool writeRegister(uint8_t reg, uint8_t value);
void dumpI2CRegister(uint8_t reg);
void initBH1745();
RawColorData getSingleColorReading();    
ProcessedLightData readBH1745Data();     
void initDHTSensor();
float readTemperature();
float readHumidity();

// Global variables
extern int prevShockVal;

#endif // SENSORS_H
