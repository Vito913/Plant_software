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
extern const int HUMIDITY_SENSOR_PIN;
extern const int DHTTYPE;
extern const int CAPACITIVE_MOISTURE_SENSOR_PIN;
extern const int SHOCK_SENSOR_PIN;

// BH1745 constants
#define BH1745_MAX_LUX 40000.0
#define BH1745_SENSITIVITY_FACTOR 0.005
#define BH1745_ADDR 0x38
#define SDA_PIN 21
#define SCL_PIN 22
#define SAMPLES_TO_AVERAGE 3

// Sensor calibration constants
extern const int dry;
extern const int wet;
extern const float LUX_CALIBRATION_FACTOR;

// Light measurement constants
extern const float GAIN_X1;
extern const float GAIN_X2;
extern const float GAIN_X16;

extern const float TIME_160MS;
extern const float TIME_320MS;
extern const float TIME_640MS;
extern const float TIME_1280MS;
extern const float TIME_2560MS;
extern const float TIME_5120MS;

// Moisture sensor constants
extern const int MOISTURE_SAMPLES;
extern const int SAMPLE_DELAY_MS;
extern const int MIN_VALID_READING;


// Function declarations
void initSensors();
void handleSensors();
String dataPacketSensorData(int plant_id);
bool checkSensor();
bool writeRegister(uint8_t reg, uint8_t value);
void dumpI2CRegister(uint8_t reg);
void initBH1745();
RawColorData getSingleColorReading();    // Renamed from getSingleReading
ProcessedLightData readBH1745Data();     // Return type updated

void initDHTSensor();
float readTemperature();
float readHumidity();

// Global variables
extern int prevShockVal;

#endif // SENSORS_H
