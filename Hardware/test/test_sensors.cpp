#include <Arduino.h>
#include <unity.h>
#include "sensors.h"
#include "DHT.h"
#include <Wire.h>
#include <ArduinoJson.h>

// Mock functions and variables
#define BH1745_SYSTEM_CONTROL 0x40 // Example value, replace with the correct one
DHT dht(HUMIDITY_SENSOR_PIN, DHTTYPE);

void setUp() {
    // Initialize sensors
    initSensors();
}

void tearDown() {
    // Cleanup if necessary
}

void test_initSensors() {
    // Test if sensors are initialized correctly
    TEST_ASSERT_TRUE(checkSensor());
}

void test_readTemperature() {
    float temperature = readTemperature();
    TEST_ASSERT_FALSE(isnan(temperature));
}

void test_readHumidity() {
    float humidity = readHumidity();
    TEST_ASSERT_FALSE(isnan(humidity));
}

void test_dataPacketSensorData() {
    String json = dataPacketSensorData(1);
    StaticJsonDocument<1024> doc;
    DeserializationError error = deserializeJson(doc, json);
    TEST_ASSERT_FALSE(error);
    TEST_ASSERT_EQUAL(1, doc["plant_id"]);
}

void test_checkSensor() {
    TEST_ASSERT_TRUE(checkSensor());
}

void test_writeRegister() {
    TEST_ASSERT_TRUE(writeRegister(BH1745_SYSTEM_CONTROL, 0x80));
}

void test_dumpI2CRegister() {
    dumpI2CRegister(BH1745_SYSTEM_CONTROL);
    // Check Serial output manually
}

void test_initBH1745() {
    initBH1745();
    TEST_ASSERT_TRUE(checkSensor());
}

void test_getSingleColorReading() {
    RawColorData data = getSingleColorReading();
    TEST_ASSERT_GREATER_THAN(0, data.clear);
}

void test_readBH1745Data() {
    ProcessedLightData data = readBH1745Data();
    TEST_ASSERT_GREATER_THAN(0, data.lux);
}

void setup() {
    UNITY_BEGIN();
    RUN_TEST(test_initSensors);
    RUN_TEST(test_readTemperature);
    RUN_TEST(test_readHumidity);
    RUN_TEST(test_dataPacketSensorData);
    RUN_TEST(test_checkSensor);
    RUN_TEST(test_writeRegister);
    RUN_TEST(test_dumpI2CRegister);
    RUN_TEST(test_initBH1745);
    RUN_TEST(test_getSingleColorReading);
    RUN_TEST(test_readBH1745Data);
    UNITY_END();
}

void loop() {
    // Empty loop
}