#include <Arduino.h>
#include "sensors.h"
#include "DHT.h"
#include <Wire.h>
#include "led.h"
#include <ArduinoJson.h>

// Global variables
const float GAIN_X1 = 1.0;
const float GAIN_X2 = 2.0;
const float GAIN_X16 = 16.0;

const float TIME_160MS = 160.0;
const float TIME_320MS = 320.0;

const int MOISTURE_MAX_VALID = 3600;
const int dry = 3250;
const int wet = 2740;
const int MOISTURE_SAMPLES = 5;
const int SAMPLE_DELAY_MS = 100;

DHT dht(HUMIDITY_SENSOR_PIN, DHTTYPE);

int prevShockVal = LOW;

// Function implementations from main.cpp
void initSensors()
{
    Serial.println("Initializing sensors...");
    pinMode(CAPACITIVE_MOISTURE_SENSOR_PIN, INPUT);
    pinMode(SHOCK_SENSOR_PIN, INPUT);
    dht.begin();
    initBH1745();
    Serial.println("Sensors initialized.");
}

float readTemperature()
{
    return dht.readTemperature();
}

float readHumidity()
{
    return dht.readHumidity();
}

float readSoilMoisture()
{
    Serial.println("Reading soil moisture...");
    int validReadings = 0;
    long sumReadings = 0;
    int attempts = 0;
    const int MAX_ATTEMPTS = 20;

    // Keep trying until we get enough valid readings or exceed max attempts
    while (validReadings < MOISTURE_SAMPLES && attempts < MAX_ATTEMPTS)
    {
        int reading = analogRead(CAPACITIVE_MOISTURE_SENSOR_PIN);
        Serial.print("Raw moisture reading: ");
        Serial.println(reading);

        // Only accept readings within our calibrated range (+/- some margin)
        if (reading <= MOISTURE_MAX_VALID && reading >= (wet - 100))
        {
            Serial.println("  Valid reading - adding to average");
            sumReadings += reading;
            validReadings++;
        }
        else if (reading > MOISTURE_MAX_VALID)
        {
            Serial.println("  Reading too high (possible disconnect) - ignoring");
        }
        else
        {
            Serial.println("  Reading too low - ignoring");
        }

        delay(SAMPLE_DELAY_MS);
        attempts++;
    }

    if (validReadings == 0)
    {
        Serial.println("Failed to get any valid moisture readings after multiple attempts!");
        return -1;
    }

    // Calculate average of valid readings
    float avgReading = sumReadings / (float)validReadings;
    Serial.print("Average of ");
    Serial.print(validReadings);
    Serial.print(" valid readings: ");
    Serial.println(avgReading);

    // Apply mapping - handle inverted scale (higher = drier)
    float moisturePercentage = map(avgReading, dry, wet, 0, 100.0);
    moisturePercentage = constrain(moisturePercentage, 0, 100);

    Serial.print("Calculated moisture %: ");
    Serial.println(moisturePercentage);

    return moisturePercentage;
}

String dataPacketSensorData(int plant_id)
{
    JsonDocument sensorData;

    // Light data
    ProcessedLightData lightData = readBH1745Data();
    sensorData["light_lux"] = lightData.lux;
    sensorData["light_rgb"]["red"] = lightData.rawData.red;
    sensorData["light_rgb"]["green"] = lightData.rawData.green;
    sensorData["light_rgb"]["blue"] = lightData.rawData.blue;
    sensorData["light_rgb"]["clear"] = lightData.rawData.clear;
    sensorData["color_temperature"] = lightData.colorTemp;
    sensorData["dominant_color"] = lightData.dominantColor;

    // Light status categorization
    if (lightData.lux >= 20000)
        sensorData["light_status"] = "Direct Sunlight";
    else if (lightData.lux >= 10000)
        sensorData["light_status"] = "Bright Indirect Light";
    else if (lightData.lux >= 2000)
        sensorData["light_status"] = "Medium Indirect Light";
    else if (lightData.lux >= 500)
        sensorData["light_status"] = "Low Light";
    else
        sensorData["light_status"] = "Very Low Light";

    // Soil moisture
    float moisture = readSoilMoisture();
    if (moisture < 0)
    {
        sensorData["soil_moisture"] = nullptr;
        Serial.println("Failed to read soil moisture!");
    }
    else
    {
        sensorData["soil_moisture"] = moisture;
    }

    // Temperature and humidity
    float temperature = readTemperature();
    float humidity = readHumidity();
    if (isnan(temperature) || isnan(humidity))
    {
        sensorData["temperature"] = nullptr;
        sensorData["humidity"] = nullptr;
        sensorData["comment"] = "Failed to read temperature and humidity";
    }
    else
    {
        sensorData["temperature"] = temperature;
        sensorData["humidity"] = humidity;
    }

    sensorData["plant_id"] = plant_id;

    String json;
    serializeJson(sensorData, json);
    return json;
}

bool checkSensor()
{
    Wire.beginTransmission(BH1745_ADDR);
    Wire.write(BH1745_SYSTEM_CONTROL);
    if (Wire.endTransmission() != 0)
    {
        Serial.println("BH1745 not found!");
        return false;
    }
    return true;
}

bool writeRegister(uint8_t reg, uint8_t value)
{
    Wire.beginTransmission(BH1745_ADDR);
    Wire.write(reg);
    Wire.write(value);
    return (Wire.endTransmission() == 0);
}

void dumpI2CRegister(uint8_t reg)
{
    Wire.beginTransmission(BH1745_ADDR);
    Wire.write(reg);
    Wire.endTransmission(false);
    Wire.requestFrom((uint8_t)BH1745_ADDR, (uint8_t)1);

    if (Wire.available())
    {
        uint8_t value = Wire.read();
        Serial.printf("Register 0x%02X = 0x%02X\n", reg, value);
    }
}

void initBH1745()
{
    Serial.println("Starting BH1745 initialization...");
    Wire.begin(SDA_PIN, SCL_PIN);
    delay(50);

    if (!checkSensor())
    {
        Serial.println("BH1745 sensor check failed.");
        Serial.println("Failed to find BH1745 sensor!");
        return;
    }

    Serial.println("BH1745 found!");

    // Software reset
    if (!writeRegister(BH1745_SYSTEM_CONTROL, 0x80))
    {
        Serial.println("Failed to reset sensor!");
        return;
    }
    delay(10);

    // Start with higher gain (16x) for better sensitivity
    if (!writeRegister(BH1745_MODE_CONTROL2, 0x12))
    {
        Serial.println("Failed to set gain!");
        return;
    }

    // Set 160ms measurement time
    if (!writeRegister(BH1745_MODE_CONTROL1, 0x00))
    {
        Serial.println("Failed to set measurement time!");
        return;
    }

    // Set manufacturer recommended mode
    if (!writeRegister(BH1745_MODE_CONTROL3, 0x02))
    {
        Serial.println("Failed to set recommended mode!");
        return;
    }

    Serial.println("BH1745 initialization complete.");
    Serial.println("BH1745 initialized successfully!");
}

RawColorData getSingleColorReading()
{
    RawColorData reading = {0, 0, 0, 0};

    Wire.beginTransmission(BH1745_ADDR);
    Wire.write(BH1745_RED_DATA_LSBs);
    if (Wire.endTransmission(false) != 0)
    {
        Serial.println("Failed to start color read!");
        return reading;
    }

    if (Wire.requestFrom((uint8_t)BH1745_ADDR, (uint8_t)8) != 8)
    {
        Serial.println("Failed to read complete color data!");
        return reading;
    }

    uint8_t buffer[8];
    for (int i = 0; i < 8; i++)
    {
        buffer[i] = Wire.read();
    }

    reading.red = buffer[0] | (buffer[1] << 8);
    reading.green = buffer[2] | (buffer[3] << 8);
    reading.blue = buffer[4] | (buffer[5] << 8);
    reading.clear = buffer[6] | (buffer[7] << 8);

    return reading;
}

ProcessedLightData readBH1745Data()
{
    Serial.println("Reading BH1745 color and light data...");
    ProcessedLightData data = {};
    static uint8_t currentGain = 2; // Start with 16x gain
    const float gainValues[] = {GAIN_X1, GAIN_X2, GAIN_X16};

    RawColorData avgReading = {0, 0, 0, 0};
    int validReadings = 0;

    for (int i = 0; i < SAMPLES_TO_AVERAGE; i++)
    {
        RawColorData reading = getSingleColorReading();
        if (reading.clear > 0 || reading.red > 0 || reading.green > 0 || reading.blue > 0)
        {
            avgReading.red += reading.red;
            avgReading.green += reading.green;
            avgReading.blue += reading.blue;
            avgReading.clear += reading.clear;
            validReadings++;
        }
        delay(5);
    }

    if (validReadings > 0)
    {
        data.rawData.red = avgReading.red / validReadings;
        data.rawData.green = avgReading.green / validReadings;
        data.rawData.blue = avgReading.blue / validReadings;
        data.rawData.clear = avgReading.clear / validReadings;

        // Auto-gain adjustment
        bool needGainChange = false;
        if (data.rawData.clear > 50000 && currentGain > 0)
        {
            currentGain--;
            needGainChange = true;
        }
        else if (data.rawData.clear < 100 && currentGain < 2)
        {
            currentGain++;
            needGainChange = true;
        }

        if (needGainChange)
        {
            uint8_t gainSetting = 0x10 | (currentGain << 1);
            if (writeRegister(BH1745_MODE_CONTROL2, gainSetting))
            {
                delay(200);
                return readBH1745Data();
            }
        }

        float gainFactor = gainValues[currentGain];
        data.lux = ((float)data.rawData.clear * (BH1745_MAX_LUX / 65535.0) *
                    (160.0 / TIME_160MS) * (1.0 / gainFactor)) *
                   LUX_CALIBRATION_FACTOR;

        Serial.print("Calculated Lux: ");
        Serial.println(data.lux);

        float total = data.rawData.red + data.rawData.green + data.rawData.blue;
        if (total > MIN_VALID_READING * 3)
        {
            data.rgb_ratio[0] = data.rawData.red / total;
            data.rgb_ratio[1] = data.rawData.green / total;
            data.rgb_ratio[2] = data.rawData.blue / total;

            if (data.rawData.red > MIN_VALID_READING)
            {
                float x = data.rawData.green / (float)data.rawData.red;
                float y = data.rawData.blue / (float)data.rawData.red;
                data.colorTemp = 449.0f * powf(x + 1.1858f, -2.718f) * powf(y + 0.044f, -0.5f) + 2000.0f;
                data.colorTemp = constrain(data.colorTemp, 1000.0f, 15000.0f);
            }

            float maxRatio = max(max(data.rgb_ratio[0], data.rgb_ratio[1]), data.rgb_ratio[2]);
            const float COLOR_THRESHOLD = 0.38;

            if (maxRatio >= COLOR_THRESHOLD)
            {
                if (data.rgb_ratio[0] == maxRatio)
                    data.dominantColor = "Red";
                else if (data.rgb_ratio[1] == maxRatio)
                    data.dominantColor = "Green";
                else if (data.rgb_ratio[2] == maxRatio)
                    data.dominantColor = "Blue";
            }
            else
            {
                if (data.colorTemp < 3500)
                    data.dominantColor = "Warm White";
                else if (data.colorTemp < 5500)
                    data.dominantColor = "Natural White";
                else
                    data.dominantColor = "Cool White";
            }
        }
    }

    return data;
}
